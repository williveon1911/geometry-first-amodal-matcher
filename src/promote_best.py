"""Promote an experiment to ``outputs/v2/best/`` only if it beats the current best val association F1.

The run directory must contain ``val_predictions.json`` and ``test_predictions.json`` produced by the
same configuration. The test file is checked with the official format validator before copying.

Usage:
  python src/promote_best.py outputs/v2/runs/<name>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = PROJECT_ROOT / "release"
BEST_DIR = PROJECT_ROOT / "outputs" / "v2" / "best"
sys.path.insert(0, str(RELEASE_DIR / "tools"))

from evaluate import evaluate  # noqa: E402
from protocol import load_json, save_json, validate_document  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--force", action="store_true", help="promote even if not better (never used for test tuning)")
    args = parser.parse_args()

    val_pred = load_json(args.run_dir / "val_predictions.json")
    test_pred = load_json(args.run_dir / "test_predictions.json")
    val_manifest = load_json(RELEASE_DIR / "val" / "manifest.json")
    test_manifest = load_json(RELEASE_DIR / "test" / "manifest.json")

    errors = validate_document(test_pred, test_manifest)
    if errors:
        print("test predictions invalid:", errors[:5])
        return 2
    metrics = evaluate(val_pred, load_json(RELEASE_DIR / "val" / "gt.json"), val_manifest)
    new = metrics["association"]["f1"]
    old = load_json(BEST_DIR / "val_metrics.json")["association"]["f1"] if (BEST_DIR / "val_metrics.json").is_file() else -1
    print(f"candidate val assoc F1 {new:.6f} vs current best {old:.6f}")
    if new <= old and not args.force:
        print("not promoted")
        return 1

    BEST_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.run_dir / "val_predictions.json", BEST_DIR / "val_predictions.json")
    shutil.copyfile(args.run_dir / "test_predictions.json", BEST_DIR / "test_predictions.json")
    save_json(BEST_DIR / "val_metrics.json", metrics)
    source = {"run_dir": str(args.run_dir.resolve().relative_to(PROJECT_ROOT)), "val_assoc_f1": new}
    config = args.run_dir / "config.json"
    if config.is_file():
        source["config"] = json.loads(config.read_text())
    (BEST_DIR / "SOURCE.json").write_text(json.dumps(source, indent=1) + "\n")
    print(f"promoted {args.run_dir} -> {BEST_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
