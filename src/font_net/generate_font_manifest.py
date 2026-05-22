import argparse
import glob
import os

from fontTools.ttLib import TTFont


CHINESE_PROBE_CODEPOINTS = [0x6C38, 0x56FD, 0x4E4B]


def scan_font_paths(font_dir):
    patterns = ["*.ttf", "*.otf", "*.ttc", "**/*.ttf", "**/*.otf", "**/*.ttc"]
    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(os.path.join(font_dir, pattern), recursive=True))
    return sorted(path for path in set(paths) if not os.path.basename(path).startswith("."))


def open_font(path):
    try:
        return TTFont(path, lazy=True, fontNumber=0)
    except TypeError:
        return TTFont(path, lazy=True)


def get_font_name(font, fallback):
    candidates = {}
    for record in font["name"].names:
        if record.nameID not in [6, 4, 16, 1]:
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
        (16, 3, 1033), (16, 1, 0),
        (1, 3, 1033), (1, 1, 0),
        (4, 3, 2052), (16, 3, 2052), (1, 3, 2052),
    ]
    for key in priority:
        if key in candidates:
            return candidates[key]

    return next(iter(candidates.values()), fallback)


def supports_chinese(font):
    try:
        cmap = font.getBestCmap()
        return bool(cmap) and all(codepoint in cmap for codepoint in CHINESE_PROBE_CODEPOINTS)
    except Exception:
        return False


def normalize_path(path, relative_to=None):
    path = os.path.abspath(path)
    if relative_to:
        return os.path.relpath(path, os.path.abspath(relative_to))
    return path


def build_manifest(font_dir, output, relative_to=None):
    font_paths = scan_font_paths(font_dir)
    rows = []
    skipped = 0

    for path in font_paths:
        try:
            font = open_font(path)
            name = get_font_name(font, os.path.splitext(os.path.basename(path))[0])
            is_cn = "YES" if supports_chinese(font) else "NO"
            font.close()
        except Exception as exc:
            skipped += 1
            print(f"Skipping {path}: {exc}")
            continue

        rows.append((name, is_cn, normalize_path(path, relative_to)))

    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output, "w", encoding="utf-8") as f:
        f.write("# name|supports_chinese|path\n")
        for name, is_cn, path in rows:
            f.write(f"{name}|{is_cn}|{path}\n")

    print(f"Wrote {len(rows)} fonts to {output}")
    if skipped:
        print(f"Skipped {skipped} incompatible font files")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a FontNet training manifest.")
    parser.add_argument("--font-dir", required=True, help="Directory containing .ttf/.otf/.ttc files.")
    parser.add_argument("--output", default="./data/font_manifest.txt", help="Manifest output path.")
    parser.add_argument("--relative-to", default=None,
                        help="Write paths relative to this directory instead of absolute paths.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_manifest(args.font_dir, args.output, args.relative_to)
