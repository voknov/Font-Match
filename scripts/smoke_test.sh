#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-/tmp/fontnet_smoke}"

cd "$ROOT_DIR"

rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR/checkpoints" "$WORK_DIR/logs" "$WORK_DIR/query_images" "$WORK_DIR/gallery_debug"
mkdir -p "$WORK_DIR/demo_fonts"

DEMO_FONT_1="data/fonts/demo/Advent_Pro/static/AdventPro-Bold.ttf"
DEMO_FONT_2="data/fonts/demo/Advent_Pro/static/AdventPro-Light.ttf"
DEMO_FONT_3="data/fonts/demo/Advent_Pro/static/AdventPro-Regular.ttf"
DEMO_FONT_4="data/fonts/demo/Noto_Sans/static/NotoSans-Regular.ttf"

for font_path in "$DEMO_FONT_1" "$DEMO_FONT_2" "$DEMO_FONT_3" "$DEMO_FONT_4"; do
  if [[ ! -f "$font_path" ]]; then
    echo "Missing expected demo font: $font_path" >&2
    exit 1
  fi
  ln -s "$ROOT_DIR/$font_path" "$WORK_DIR/demo_fonts/$(basename "$font_path")"
done

echo "[1/5] Generating demo font manifest"
"$PYTHON_BIN" src/font_net/generate_font_manifest.py \
  --font-dir "$WORK_DIR/demo_fonts" \
  --output "$WORK_DIR/font_manifest.txt"

echo "[2/5] Training a tiny smoke-test model"
"$PYTHON_BIN" src/font_net/train.py \
  --manifest "$WORK_DIR/font_manifest.txt" \
  --checkpoint-dir "$WORK_DIR/checkpoints" \
  --log-dir "$WORK_DIR/logs" \
  --arch mobilenet_v3_small \
  --epochs 1 \
  --batch-size 4 \
  --num-workers 0 \
  --train-samples 16 \
  --val-samples 8 \
  --single-process

echo "[3/5] Building a tiny gallery"
"$PYTHON_BIN" src/font_net/build_font_gallery.py \
  --font-dir "$WORK_DIR/demo_fonts" \
  --model-path "$WORK_DIR/checkpoints/best_model.pth" \
  --output "$WORK_DIR/font_gallery.pth" \
  --debug-dir "$WORK_DIR/gallery_debug" \
  --arch mobilenet_v3_small \
  --max-chars 5

echo "[4/5] Rendering query images"
"$PYTHON_BIN" - <<'PY'
import os
from PIL import Image, ImageDraw, ImageFont

out_dir = os.environ.get("WORK_DIR", "/tmp/fontnet_smoke")
query_dir = os.path.join(out_dir, "query_images")
os.makedirs(query_dir, exist_ok=True)

samples = [
    ("data/fonts/demo/Advent_Pro/static/AdventPro-Bold.ttf", "A", "query_advent_bold_A.png"),
    ("data/fonts/demo/Advent_Pro/static/AdventPro-Light.ttf", "G", "query_advent_light_G.png"),
    ("data/fonts/demo/Noto_Sans/static/NotoSans-Regular.ttf", "S", "query_noto_sans_S.png"),
]

for font_path, text, filename in samples:
    img = Image.new("RGB", (96, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 54)
    bbox = draw.textbbox((0, 0), text, font=font)
    x = (96 - (bbox[2] - bbox[0])) // 2
    y = (64 - (bbox[3] - bbox[1])) // 2
    draw.text((x, y), text, font=font, fill=(0, 0, 0))
    img.save(os.path.join(query_dir, filename))

print(f"Wrote query images to {query_dir}")
PY

echo "[5/5] Running gallery inference"
"$PYTHON_BIN" src/font_net/inference_from_gallery.py \
  --model-path "$WORK_DIR/checkpoints/best_model.pth" \
  --gallery-path "$WORK_DIR/font_gallery.pth" \
  --image-dir "$WORK_DIR/query_images" \
  --output "$WORK_DIR/inference_result.jpg" \
  --arch mobilenet_v3_small \
  --top-k 3

echo
echo "Smoke test complete."
echo "Outputs:"
echo "  $WORK_DIR/checkpoints/best_model.pth"
echo "  $WORK_DIR/font_gallery.pth"
echo "  $WORK_DIR/inference_result.jpg"
