"""Convert the release train/val amodal GT into a single-class YOLO detection dataset.

Each scene contributes two independent images (views A and B). Every GT box
becomes one YOLO label line ``0 xc yc w h`` normalized by the image size.
The test split is never touched.

Usage:
    python src/prepare_yolo_dataset.py
    python src/prepare_yolo_dataset.py --copy      # copy images instead of symlinking
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = PROJECT_ROOT / "release"
SPLITS = ("train", "val")
VIEWS = ("a", "b")


def box_to_yolo(box: list[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    """Clip an xyxy pixel box to the image and return normalized (xc, yc, w, h), or None if degenerate."""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return (
        (x1 + x2) / 2.0 / width,
        (y1 + y2) / 2.0 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def convert_split(split: str, out_dir: Path, copy: bool) -> dict[str, int]:
    split_dir = RELEASE_DIR / split
    manifest = json.loads((split_dir / "manifest.json").read_text())
    gt = json.loads((split_dir / "gt.json").read_text())

    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "boxes": 0, "skipped_boxes": 0}
    for pair_id, pair in manifest["pairs"].items():
        records = gt.get(pair_id, [])
        for view in VIEWS:
            info = pair[view]
            src_img = split_dir / info["image"]
            if not src_img.is_file():
                raise FileNotFoundError(src_img)
            link_or_copy(src_img, img_out / src_img.name, copy)

            lines = []
            for rec in records:
                box = rec.get(f"bbox_{view}")
                if box is None:
                    continue
                yolo_box = box_to_yolo(box, info["width"], info["height"])
                if yolo_box is None:
                    stats["skipped_boxes"] += 1
                    continue
                lines.append("0 " + " ".join(f"{v:.6f}" for v in yolo_box))

            (lbl_out / f"{src_img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats["images"] += 1
            stats["boxes"] += len(lines)
    return stats


def write_data_yaml(out_dir: Path) -> Path:
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "names:\n"
        "  0: object\n"
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "yolo_dataset")
    parser.add_argument("--copy", action="store_true", help="copy images instead of symlinking them")
    args = parser.parse_args()

    for split in SPLITS:
        stats = convert_split(split, args.out, args.copy)
        print(
            f"{split}: {stats['images']} images, {stats['boxes']} boxes"
            f" ({stats['boxes'] / max(stats['images'], 1):.1f} per image),"
            f" {stats['skipped_boxes']} degenerate boxes skipped"
        )
    print(f"wrote {write_data_yaml(args.out)}")


if __name__ == "__main__":
    main()
