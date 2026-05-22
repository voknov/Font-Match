import argparse
import glob
import os

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont

from model import build_model


CHARS_FULL = (
    "AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPpQqRrSsTtUuVvWwXxYyZz"
    "0123456789&@?!永国之我爱长期间三今一乙二十丁厂七卜八人入酬鹰爨齉欝口田回品森凹凸飞风气"
)
CHARS_EN = "AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPpQqRrSsTtUuVvWwXxYyZz0123456789&@?!"
BLACKLIST_FONTS = [
    "Wingdings", "Webdings", "Symbol", "Zapf Dingbats",
    "Apple Color Emoji", "LastResort", "Braille",
]


def get_font_obj(path, index=0):
    try:
        if path.lower().endswith(".ttc"):
            return TTFont(path, fontNumber=index)
        return TTFont(path)
    except Exception:
        return None


def get_num_subfonts(path):
    if not path.lower().endswith(".ttc"):
        return 1
    try:
        collection = TTCollection(path)
        count = len(collection.fonts)
        for font in collection.fonts:
            font.close()
        return count
    except Exception:
        return 1


def check_supports_chinese(font_obj):
    if font_obj is None:
        return False
    try:
        cmap = font_obj.getBestCmap()
        return bool(cmap) and 0x6C38 in cmap and 0x56FD in cmap
    except Exception:
        return False


def get_font_family_name(font_obj, fallback_name="Unknown"):
    if font_obj is None:
        return fallback_name

    candidates = {}
    for record in font_obj["name"].names:
        if record.nameID not in [6, 4]:
            continue
        try:
            text = record.toUnicode()
        except Exception:
            continue
        if text:
            candidates[(record.nameID, record.platformID, record.langID)] = text

    priority = [
        (6, 3, 1033), (6, 1, 0),
        (4, 3, 1033), (4, 1, 0),
        (4, 3, 2052),
    ]
    for key in priority:
        if key in candidates:
            return candidates[key]

    for key, value in candidates.items():
        if key[0] == 6:
            return value

    return next(iter(candidates.values()), fallback_name)


def scan_font_paths(font_dir):
    exts = ["*.ttf", "*.otf", "*.ttc", "**/*.ttf", "**/*.otf", "**/*.ttc"]
    raw_paths = []
    for ext in exts:
        raw_paths.extend(glob.glob(os.path.join(font_dir, ext), recursive=True))
    return sorted(path for path in set(raw_paths) if not os.path.basename(path).startswith("."))


class GalleryBuilder:
    def __init__(self, font_dir, transform, device, img_size=64, debug_dir=None, min_chars=5, max_chars=None):
        self.font_dir = font_dir
        self.transform = transform
        self.device = device
        self.img_size = img_size
        self.debug_dir = debug_dir
        self.min_chars = min_chars
        self.max_chars = max_chars
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
        self.font_paths = scan_font_paths(font_dir)
        print(f"Found {len(self.font_paths)} font files in {font_dir}")

    def build(self, model):
        feats, imgs, names, paths = [], [], [], []
        processed_names = set()

        with torch.no_grad():
            for f_path in self.font_paths:
                for sub_idx in range(get_num_subfonts(f_path)):
                    try:
                        font_obj = get_font_obj(f_path, sub_idx)
                        if font_obj is None:
                            continue

                        real_name = get_font_family_name(font_obj, os.path.basename(f_path))
                        if any(blocked in real_name for blocked in BLACKLIST_FONTS):
                            print(f"Skipping symbol font: {real_name}")
                            continue
                        if real_name in processed_names:
                            continue

                        cmap = font_obj.getBestCmap()
                        if not cmap:
                            continue

                        is_cn = check_supports_chinese(font_obj)
                        sample_set = CHARS_FULL if is_cn else CHARS_EN

                        try:
                            pill_font = ImageFont.truetype(f_path, int(self.img_size * 0.7), index=sub_idx)
                        except Exception:
                            continue

                        char_feats = []
                        rep_img = None
                        valid_chars = 0

                        for char in sample_set:
                            if ord(char) not in cmap:
                                continue

                            img = Image.new("RGB", (self.img_size, self.img_size), (255, 255, 255))
                            draw = ImageDraw.Draw(img)

                            try:
                                bbox = draw.textbbox((0, 0), char, font=pill_font)
                                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                                if w <= 0 or h <= 0:
                                    continue
                                draw.text(
                                    ((self.img_size - w) // 2, (self.img_size - h) // 2),
                                    char,
                                    font=pill_font,
                                    fill=(0, 0, 0),
                                )
                            except Exception:
                                continue

                            feat = model(self.transform(img).unsqueeze(0).to(self.device))
                            char_feats.append(feat)
                            valid_chars += 1
                            if (is_cn and char == "永") or (not is_cn and char == "A"):
                                rep_img = img
                            if self.max_chars and valid_chars >= self.max_chars:
                                break

                        if valid_chars < self.min_chars:
                            continue

                        avg_feat = F.normalize(torch.stack(char_feats).mean(dim=0), p=2, dim=1)
                        processed_names.add(real_name)
                        feats.append(avg_feat)
                        imgs.append(rep_img or img)
                        names.append(real_name)
                        paths.append(f_path)

                        tag = "CN" if is_cn else "EN"
                        if self.debug_dir and rep_img:
                            safe_name = "".join(c for c in real_name if c.isalnum() or c in (" ", "_")).strip()
                            rep_img.save(os.path.join(self.debug_dir, f"{tag}_{safe_name}.png"))
                        print(f"Added: [{tag}] {real_name} (Chars: {valid_chars})")

                    except Exception as exc:
                        print(f"Skipping incompatible font: {os.path.basename(f_path)} "
                              f"(Index {sub_idx}). Error: {exc}")

        if not feats:
            raise RuntimeError("No valid font features were extracted.")

        return torch.cat(feats, dim=0), imgs, names, paths


def load_model(model_path, arch, embed_dim, device):
    args = argparse.Namespace(arch=arch, embed_dim=embed_dim, pretrained=False)
    model = build_model(args).to(device)
    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Build a FontNet vector gallery from a font directory.")
    parser.add_argument("--font-dir", required=True, help="Directory containing .ttf/.otf/.ttc files.")
    parser.add_argument("--model-path", required=True, help="Trained FontNet checkpoint.")
    parser.add_argument("--output", default="./data/font_gallery.pth", help="Output .pth gallery path.")
    parser.add_argument("--debug-dir", default=None, help="Optional directory for representative glyph images.")
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "mobilenet_v3_small"])
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--min-chars", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=None,
                        help="Optional cap on sampled characters per font, useful for smoke tests.")
    return parser.parse_args()


def main():
    cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg.model_path, cfg.arch, cfg.embed_dim, device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    builder = GalleryBuilder(
        cfg.font_dir,
        transform,
        device,
        img_size=cfg.img_size,
        debug_dir=cfg.debug_dir,
        min_chars=cfg.min_chars,
        max_chars=cfg.max_chars,
    )
    g_feats, g_imgs, g_names, g_paths = builder.build(model)

    output_dir = os.path.dirname(cfg.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save({
        "gallery_feats": g_feats.cpu(),
        "gallery_imgs": g_imgs,
        "gallery_names": g_names,
        "gallery_paths": g_paths,
        "arch": cfg.arch,
        "embed_dim": cfg.embed_dim,
        "img_size": cfg.img_size,
    }, cfg.output)

    print(f"\n[Done] Gallery saved to {cfg.output}. Total fonts: {len(g_names)}")


if __name__ == "__main__":
    main()
