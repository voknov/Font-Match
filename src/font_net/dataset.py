import glob
import os
import random

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class ResizeUnconditionally:
    def __init__(self, h, w):
        self.h = h
        self.w = w

    def __call__(self, img):
        return img.resize((self.w, self.h), Image.Resampling.BILINEAR)


class TextManager:
    """Load the font manifest and character pools used for dynamic rendering."""

    def __init__(self, training_list_path, char_file):
        self.font_info = self._load_font_list(training_list_path)
        self.cn_chars, self.en_chars = self._load_chars(char_file)
        self.font_cmaps = {}
        print(f"[Dataset] Loaded {len(self.font_info)} training fonts from manifest")

    def _load_font_list(self, path):
        info = []
        if not os.path.exists(path):
            raise FileNotFoundError(f"Font manifest not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                if len(parts) < 3:
                    continue
                info.append({
                    "name": parts[0],
                    "is_cn": parts[1].upper() == "YES",
                    "path": parts[2],
                })
        if not info:
            raise ValueError(f"Font manifest is empty: {path}")
        return info

    def _load_chars(self, char_file):
        if not os.path.exists(char_file):
            return list("永和九年兰亭集序"), list("AaBb123")
        with open(char_file, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read().replace("\n", "").replace(" ", "")
        unique_chars = list(set(content))
        cn_chars = [c for c in unique_chars if "\u4e00" <= c <= "\u9fff"]
        en_chars = list("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
        return cn_chars, en_chars

    def get_font_cmap(self, font_path):
        if font_path not in self.font_cmaps:
            try:
                font = TTFont(font_path, lazy=True)
                self.font_cmaps[font_path] = font.getBestCmap() or {}
                font.close()
            except Exception:
                self.font_cmaps[font_path] = {}
        return self.font_cmaps[font_path]

    def get_random_font_idx(self):
        return random.randint(0, len(self.font_info) - 1)

    def get_font_item(self, idx):
        return self.font_info[idx]


class ImageRenderer:
    """Render random glyph images from manifest fonts."""

    def __init__(self, text_manager, bg_dir=None, canvas_size=128):
        self.tm = text_manager
        self.canvas_size = canvas_size
        self.bg_paths = []
        if bg_dir and os.path.exists(bg_dir):
            self.bg_paths = glob.glob(os.path.join(bg_dir, "*.[jJ][pP][gG]")) + \
                            glob.glob(os.path.join(bg_dir, "*.[pP][nN][gG]"))

    def render(self, font_idx, lang="cn"):
        font_item = self.tm.get_font_item(font_idx)
        cmap = self.tm.get_font_cmap(font_item["path"])

        for attempt in range(40):
            curr_lang = lang if attempt < 15 else "en"
            char_pool = self.tm.cn_chars if curr_lang == "cn" else self.tm.en_chars
            char = random.choice(char_pool)
            if ord(char) not in cmap:
                continue

            font_size = random.randint(int(self.canvas_size * 0.6), int(self.canvas_size * 0.85))
            try:
                font = ImageFont.truetype(font_item["path"], font_size)
            except Exception:
                font = ImageFont.load_default()

            temp_size = int(self.canvas_size * 2.0)
            img = Image.new("RGB", (temp_size, temp_size), (255, 255, 255))
            draw = ImageDraw.Draw(img)

            bbox = draw.textbbox((0, 0), char, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if tw < 8 or th < 8:
                continue

            ideal_tx, ideal_ty = (temp_size - tw) // 2, (temp_size - th) // 2
            max_shift = int(self.canvas_size * 0.12)
            shift_x = random.randint(-max_shift, max_shift)
            shift_y = random.randint(-max_shift, max_shift)
            draw.text((ideal_tx + shift_x, ideal_ty + shift_y), char, font=font, fill=(0, 0, 0))

            left = (temp_size - self.canvas_size) // 2
            top = (temp_size - self.canvas_size) // 2
            img = img.crop((left, top, left + self.canvas_size, top + self.canvas_size))

            if random.random() < 0.5:
                img = ImageOps.invert(img)
            if self.bg_paths and random.random() < 0.3:
                try:
                    bg = Image.open(random.choice(self.bg_paths)).convert("RGB").resize(
                        (self.canvas_size, self.canvas_size)
                    )
                    img = Image.blend(img, bg, alpha=0.1)
                except Exception:
                    pass
            if random.random() < 0.5:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))

            return img

        return Image.new("RGB", (self.canvas_size, self.canvas_size), (255, 255, 255))


class DynamicTextDataset(Dataset):
    """Dynamically render anchor, positive, and negative glyph triplets."""

    def __init__(self, num_samples, transform=None,
                 training_list_path="./data/font_manifest.txt",
                 char_file="./data/gb2312.txt",
                 bg_dir=None):
        self.num_samples = num_samples
        self.transform = transform
        self.tm = TextManager(training_list_path, char_file)
        self.renderer = ImageRenderer(self.tm, bg_dir)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        idx_a = self.tm.get_random_font_idx()
        item_a = self.tm.get_font_item(idx_a)
        lang_a = "cn" if (item_a["is_cn"] and random.random() < 0.7) else "en"
        lang_p = "cn" if (item_a["is_cn"] and random.random() < 0.5) else "en"

        idx_n = self.tm.get_random_font_idx()
        while idx_n == idx_a:
            idx_n = self.tm.get_random_font_idx()
        item_n = self.tm.get_font_item(idx_n)
        lang_n = "cn" if (item_n["is_cn"] and random.random() < 0.5) else "en"

        img_a = self.renderer.render(idx_a, lang=lang_a)
        img_p = self.renderer.render(idx_a, lang=lang_p)
        img_n = self.renderer.render(idx_n, lang=lang_n)

        if self.transform:
            img_a, img_p, img_n = self.transform(img_a), self.transform(img_p), self.transform(img_n)

        return img_a, img_p, img_n, torch.tensor(idx_a, dtype=torch.long)


if __name__ == "__main__":
    import torchvision.utils as vutils

    vis_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    ds = DynamicTextDataset(num_samples=16, transform=vis_transform)
    batch_list = []
    for i in range(8):
        a, p, n, _ = ds[i]
        batch_list.extend([a, p, n])
        print(f"Rendered triplet {i}")

    vutils.save_image(batch_list, "v1_debug_report.jpg", nrow=3, normalize=False)
    print("Preview image saved to v1_debug_report.jpg")
