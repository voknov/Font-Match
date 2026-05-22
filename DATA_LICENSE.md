# Data and Font Licensing

This repository includes a tiny demo font set so the project can run immediately after clone.

This project is maintained by VOKNOV, the technology brand of Hangzhou Xueyizhiyong Technology Co., Ltd. (杭州学以致用科技有限责任公司). Website: https://www.pictech.cc.

## Included Demo Fonts

The demo fonts are stored recursively in `data/fonts/demo/`:

- `Advent_Pro/`
- `Noto_Sans/`

The following bundled font files belong to their respective owners and are open source under the **SIL Open Font License 1.1 (OFL)**:

- Advent Pro (`Advent_Pro/`)
  - `AdventPro-Bold.ttf`
  - `AdventPro-Light.ttf`
  - `AdventPro-Regular.ttf`
  - Additional Advent Pro static and variable font files included under `data/fonts/demo/Advent_Pro/`
- Noto Sans (`Noto_Sans/`)
  - `NotoSans-Regular.ttf`
  - Additional Noto Sans static and variable font files included under `data/fonts/demo/Noto_Sans/`

Detailed font license terms are available in each font directory's `OFL.txt` file:

- `data/fonts/demo/Advent_Pro/OFL.txt`
- `data/fonts/demo/Noto_Sans/OFL.txt`

Each family directory also includes its upstream `README.txt` file. These fonts are intended for demo and smoke-test use.

The code in this repository is released under the MIT License. Bundled demo fonts are covered by their upstream SIL Open Font License files. Keep the original font license terms when replacing, redistributing, or expanding the bundled font set.

## What Is Not Included

The repository intentionally does not include:

- commercial font collections,
- operating-system font directories,
- poster or e-commerce training images,
- production checkpoints,
- full training datasets.

Users who train production models should use fonts and image assets they have the right to use.

## Manifest Format

Training uses a plain text manifest:

```text
name|supports_chinese|path
AdventPro-Regular|NO|data/fonts/demo/Advent_Pro/static/AdventPro-Regular.ttf
```

Generate a manifest from a local font directory with:

```bash
python src/font_net/generate_font_manifest.py \
  --font-dir data/fonts/demo \
  --output data/font_manifest.txt
```
