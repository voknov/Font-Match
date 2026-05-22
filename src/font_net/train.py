import argparse
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from dataset import DynamicTextDataset, ResizeUnconditionally
from loss import build_loss
from model import build_model


@dataclass
class TrainConfig:
    manifest: str
    char_file: str
    bg_dir: Optional[str]
    checkpoint_dir: str
    log_dir: str
    resume: Optional[str]
    arch: str
    embed_dim: int
    pretrained: bool
    margin: float
    epochs: int
    lr: float
    weight_decay: float
    batch_size: int
    num_workers: int
    img_size: int
    train_samples: int
    val_samples: int
    val_epoch_step: int
    grad_clip_norm: float
    master_port: str


def ddp_enabled():
    return dist.is_available() and dist.is_initialized()


def choose_device(rank: int, world_size: int):
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        return device
    if world_size == 1 and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def validate_one_epoch(model: nn.Module, val_dataloader: DataLoader, criterion: nn.Module,
                       device: torch.device, rank: int):
    model.eval()
    total_val_loss = torch.tensor(0.0, device=device)
    total_correct = torch.tensor(0.0, device=device)
    total_samples = torch.tensor(0.0, device=device)
    use_amp = device.type == "cuda"

    pbar = tqdm(val_dataloader, desc=f"[Rank {rank}] Validating", disable=(rank != 0))

    with torch.no_grad():
        for batch in pbar:
            img_a, img_p, img_n, _ = batch
            img_a = img_a.to(device, non_blocking=use_amp)
            img_p = img_p.to(device, non_blocking=use_amp)
            img_n = img_n.to(device, non_blocking=use_amp)
            batch_len = img_a.size(0)

            with autocast(enabled=use_amp):
                images = torch.cat([img_a, img_p, img_n], dim=0)
                embeddings = model(images)
                emb_a, emb_p, emb_n = torch.split(embeddings, batch_len, dim=0)
                loss = criterion(emb_a, emb_p, emb_n)
                sim_p = F.cosine_similarity(emb_a, emb_p)
                sim_n = F.cosine_similarity(emb_a, emb_n)
                correct = (sim_p > sim_n).sum()

            total_val_loss += loss * batch_len
            total_correct += correct
            total_samples += batch_len

    if ddp_enabled():
        dist.all_reduce(total_val_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_correct, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)

    avg_loss = total_val_loss.item() / max(total_samples.item(), 1.0)
    accuracy = total_correct.item() / max(total_samples.item(), 1.0)

    if rank == 0:
        print(f"Validation Results - Loss: {avg_loss:.4f} | Triplet Acc: {accuracy * 100:.2f}%")

    return avg_loss, accuracy


def main_worker(rank: int, world_size: int, cfg: TrainConfig):
    if world_size > 1:
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", cfg.master_port)
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, rank=rank, world_size=world_size)

    device = choose_device(rank, world_size)
    use_amp = device.type == "cuda"

    data_transform = transforms.Compose([
        ResizeUnconditionally(cfg.img_size, cfg.img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    train_dataset = DynamicTextDataset(
        num_samples=cfg.train_samples,
        transform=data_transform,
        char_file=cfg.char_file,
        bg_dir=cfg.bg_dir,
        training_list_path=cfg.manifest,
    )
    val_dataset = DynamicTextDataset(
        num_samples=cfg.val_samples,
        transform=data_transform,
        char_file=cfg.char_file,
        bg_dir=cfg.bg_dir,
        training_list_path=cfg.manifest,
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) \
        if world_size > 1 else None
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) \
        if world_size > 1 else None

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=cfg.num_workers > 0,
    )

    args = argparse.Namespace(
        arch=cfg.arch,
        embed_dim=cfg.embed_dim,
        pretrained=cfg.pretrained,
        margin=cfg.margin,
    )
    model = build_model(args).to(device)

    if world_size > 1:
        if device.type == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = DDP(model, device_ids=[rank], find_unused_parameters=False)
        else:
            model = DDP(model, find_unused_parameters=False)

    criterion = build_loss(args).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = GradScaler(enabled=use_amp)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    start_epoch = 0
    best_acc = -1.0
    real_model = model.module if hasattr(model, "module") else model

    if cfg.resume and os.path.exists(cfg.resume):
        ckpt = torch.load(cfg.resume, map_location=device)
        real_model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", -1) + 1
        best_acc = ckpt.get("best_acc", 0.0)
        if rank == 0:
            print(f"Resumed from epoch {start_epoch}, Best Acc: {best_acc:.4f}")

    writer = SummaryWriter(cfg.log_dir) if rank == 0 else None

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", disable=(rank != 0))
        for batch_idx, batch in enumerate(pbar):
            img_a, img_p, img_n, _ = batch
            img_a = img_a.to(device, non_blocking=use_amp)
            img_p = img_p.to(device, non_blocking=use_amp)
            img_n = img_n.to(device, non_blocking=use_amp)
            batch_len = img_a.size(0)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                combined_input = torch.cat([img_a, img_p, img_n], dim=0)
                combined_output = model(combined_input)
                emb_a, emb_p, emb_n = torch.split(combined_output, batch_len, dim=0)
                loss = criterion(emb_a, emb_p, emb_n)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[Warning] Loss is NaN/Inf at Epoch {epoch}, Batch {batch_idx}. Skipping.")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            if rank == 0 and batch_idx % 10 == 0:
                step = epoch * len(train_loader) + batch_idx
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")
                writer.add_scalar("Train/Batch_Loss", loss.item(), step)

        lr_scheduler.step()

        if (epoch + 1) % cfg.val_epoch_step == 0:
            val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device, rank)
            if rank == 0:
                writer.add_scalar("Val/Loss", val_loss, epoch)
                writer.add_scalar("Val/Accuracy", val_acc, epoch)
                real_model = model.module if hasattr(model, "module") else model

                if val_acc > best_acc:
                    best_acc = val_acc
                    torch.save(real_model.state_dict(), os.path.join(cfg.checkpoint_dir, "best_model.pth"))
                    print(f" -> New Best Model Saved! Acc: {best_acc:.4f}")

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": real_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_acc": best_acc,
                    "arch": cfg.arch,
                    "embed_dim": cfg.embed_dim,
                }, os.path.join(cfg.checkpoint_dir, f"epoch_{epoch + 1}.pth"))

    if rank == 0:
        writer.close()
        print("Training Complete.")

    if ddp_enabled():
        dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser(description="Train FontNet embeddings.")
    parser.add_argument("--manifest", required=True, help="Font manifest file: name|YES/NO|path")
    parser.add_argument("--char-file", default="./data/gb2312.txt")
    parser.add_argument("--bg-dir", default=None, help="Optional background image directory for augmentation.")
    parser.add_argument("--checkpoint-dir", default="./checkpoints")
    parser.add_argument("--log-dir", default="./logs/font_net")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "mobilenet_v3_small"])
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--pretrained", action="store_true", help="Use torchvision pretrained weights.")
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--val-samples", type=int, default=2000)
    parser.add_argument("--val-epoch-step", type=int, default=1)
    parser.add_argument("--grad-clip-norm", type=float, default=2.0)
    parser.add_argument("--master-port", default="12355")
    parser.add_argument("--single-process", action="store_true", help="Disable multi-GPU DDP even when CUDA GPUs exist.")
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    os.makedirs(cli.checkpoint_dir, exist_ok=True)
    os.makedirs(cli.log_dir, exist_ok=True)

    config = TrainConfig(**{k: v for k, v in vars(cli).items() if k != "single_process"})
    n_gpus = torch.cuda.device_count()
    world_size = n_gpus if n_gpus > 1 and not cli.single_process else 1
    print(f"Starting training with world_size={world_size}")

    if world_size > 1:
        mp.spawn(main_worker, nprocs=world_size, args=(world_size, config))
    else:
        main_worker(0, 1, config)
