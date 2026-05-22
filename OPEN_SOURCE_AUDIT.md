# Open Source Audit

VOKNOV Font Match is being reduced to a minimal `font_net` open-source path that can train and run inference on Linux and macOS.

## Keep For Open Source

### Core model path

- `src/font_net/model.py`
  - Defines `FontNet`, the embedding network.
- `src/font_net/dataset.py`
  - Dynamically renders font glyph triplets for training.
- `src/font_net/loss.py`
  - Defines the triplet loss used by training.
- `src/font_net/train.py`
  - CLI training entry point.
- `src/font_net/build_font_gallery.py`
  - CLI gallery builder; supports TTC sub-fonts and skips incompatible fonts.
- `src/font_net/inference_from_gallery.py`
- `src/font_net/generate_font_manifest.py`
  - CLI tool for scanning a local font directory and generating the training manifest.
- `src/font_net/inference_from_gallery.py`
  - CLI gallery-based inference path for real images.

### Minimal data

- `data/gb2312.txt`
  - Character source used by the dynamic dataset.

## Moved To `_pending_delete`

These files are not deleted yet. They are isolated so the open-source surface is easy to review.

### Experimental or duplicated scripts

Moved to `_pending_delete/src_font_net_experiments/`:

- Platform-specific gallery builder copies: `build_font_gallery*.py`
- Versioned inference copies: `inference_from_gallery_01.py`, `inference_from_gallery_02.py`, `inference_from_gallery_03.py`
- Bridge inference experiments: `inference_gallery_bridge*.py`
- One-off checks and utilities: `check_double.py`, `check_vector_alignment.py`, `compare_font_names.py`, `list_font_name.py`
- Local sample generators: `create_samples_font_image.py`, `create_single_char_image.py`
- Earlier direct/demo inference scripts: `inference.py`, `inference_real.py`

Reason: these are useful history, but not part of the minimal train + gallery + inference path.

### Data assets

Moved to `_pending_delete/data_assets/`:

- `data/online/`
  - Contains macOS, Windows, and web font files. Many of these are system or commercial fonts and should not be published in this repository.
- `data/posters/`
  - Contains about 1000 poster/e-commerce images. These are training noise assets and should not be published without confirmed licensing.
- `data/ocr_all_3px/`
  - OCR/debug image samples, not required for `font_net`.
- `data/generated_samples/`
  - Generated/debug sample images, not required for the minimal path.
- `data/font_training_list_clean.txt`
- `data/font_training_list_clean_linux.txt`
  - Both contain absolute local/server font paths and references to commercial font collections.
- `data/gbk.txt`
  - Not referenced by the current minimal `font_net` path.

### Local project files

Moved to `_pending_delete/project_local/`:

- `.idea/`
- `logs/`
- `.DS_Store` files

Reason: editor metadata, local logs, and OS metadata should not be part of the open-source repository.

## Next Cleanup Tasks

- Add a tiny checked-in sample manifest or README example instead of shipping fonts.
- Add `requirements.txt` or `pyproject.toml`.
- Add README instructions for:
  - preparing a local font directory,
  - generating a training manifest,
  - training,
  - building a gallery,
  - running inference.
