"""Diagnose validation errors using the official course matching protocol.

The categories intentionally separate the evaluator's one-to-one matching failures:
- wrong_pair: both predicted boxes match GT, but to different objects;
- duplicate_box: an unmatched prediction still overlaps an already claimed GT at IoU >= threshold;
- inaccurate_box: an unmatched prediction overlaps some GT, but below the threshold;
- false_positive_box: an unmatched prediction has zero overlap with every GT box;
- missed_detection: a GT box left unmatched by every prediction;
- one_sided: a submitted record with exactly one box.

Usage:
  python3 src/error_analysis.py --pred outputs/v2/phase0/val_predictions.json \
    --gt release/val/gt.json --manifest release/val/manifest.json \
    --out outputs/v2/phase0/error_analysis.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "release" / "tools"
sys.path.insert(0, str(TOOLS_DIR))

from evaluate import collect, iou, match_detections  # noqa: E402
from protocol import VIEWS, load_json, validate_document  # noqa: E402


def _best_overlap(box: list[float], truth: list[dict[str, Any]], view: str) -> float:
    return max((iou(box, record[f"bbox_{view}"]) for record in truth
                if record[f"bbox_{view}"] is not None), default=0.0)


def analyze(prediction: dict, gt: dict, manifest: dict, threshold: float = 0.5) -> dict:
    for name, document in (("prediction", prediction), ("GT", gt)):
        errors = validate_document(document, manifest)
        if errors:
            raise ValueError(name + ": " + "; ".join(errors))

    pred_boxes, gt_boxes = collect(prediction), collect(gt)
    mapping = match_detections(pred_boxes, gt_boxes, threshold)
    totals: Counter[str] = Counter()
    scenes = []

    for pid in sorted(gt):
        records, truth = prediction[pid], gt[pid]
        counts: Counter[str] = Counter()
        matched_gt = {view: set() for view in VIEWS}

        for record_index, record in enumerate(records):
            present = [view for view in VIEWS if record[f"bbox_{view}"] is not None]
            if len(present) == 1:
                counts["one_sided"] += 1

            matched = {}
            for view in present:
                key = (pid, view, record_index)
                gt_index = mapping.get(key)
                if gt_index is not None:
                    matched[view] = gt_index
                    matched_gt[view].add(gt_index)
                    continue

                overlap = _best_overlap(record[f"bbox_{view}"], truth, view)
                if overlap >= threshold:
                    counts["duplicate_box"] += 1
                elif overlap > 0:
                    counts["inaccurate_box"] += 1
                else:
                    counts["false_positive_box"] += 1

            if len(present) == 2:
                ga, gb = matched.get("a"), matched.get("b")
                if ga is not None and gb is not None:
                    if ga == gb:
                        counts["correct_pair"] += 1
                    else:
                        counts["wrong_pair"] += 1
                elif ga is not None or gb is not None:
                    counts["association_with_bad_box"] += 1
                else:
                    counts["association_with_two_bad_boxes"] += 1

        for view in VIEWS:
            counts[f"missed_detection_{view}"] = len(truth) - len(matched_gt[view])
        counts["missed_detection"] = counts["missed_detection_a"] + counts["missed_detection_b"]
        counts["count_error"] = len(records) - len(truth)

        # Association errors get greater weight because association F1 is primary.
        severity = (2 * counts["wrong_pair"] + 2 * counts["association_with_bad_box"]
                    + 2 * counts["association_with_two_bad_boxes"] + counts["missed_detection"]
                    + counts["duplicate_box"] + counts["inaccurate_box"]
                    + counts["false_positive_box"] + counts["one_sided"])
        scene = {
            "pair_id": pid,
            "gt_count": len(truth),
            "predicted_count": len(records),
            "severity": severity,
            **dict(counts),
        }
        scenes.append(scene)
        for key, value in counts.items():
            if key != "count_error":
                totals[key] += value

    scenes.sort(key=lambda row: (-row["severity"], row["pair_id"]))
    return {
        "iou_threshold": threshold,
        "definitions": {
            "duplicate_box": "unmatched prediction with IoU >= threshold to a GT already claimed one-to-one",
            "inaccurate_box": "unmatched prediction with 0 < best GT IoU < threshold",
            "false_positive_box": "unmatched prediction with zero IoU to every GT in that view",
            "missed_detection": "GT box not matched by the official evaluator",
            "wrong_pair": "both boxes match GT boxes, but to different object indices",
            "one_sided": "record containing exactly one submitted box",
        },
        "totals": dict(totals),
        "worst_20": scenes[:20],
        "per_pair": sorted(scenes, key=lambda row: row["pair_id"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    try:
        result = analyze(load_json(args.pred), load_json(args.gt), load_json(args.manifest), args.iou)
    except (OSError, ValueError) as error:
        print(json.dumps({"valid": False, "errors": [str(error)]}, indent=2))
        return 2

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    print("Error totals:")
    for key, value in sorted(result["totals"].items()):
        print(f"  {key}: {value}")
    print("Worst 20 scenes:")
    for row in result["worst_20"]:
        print(f"  {row['pair_id']}: severity={row['severity']} wrong_pair={row.get('wrong_pair', 0)} "
              f"bad_assoc={row.get('association_with_bad_box', 0) + row.get('association_with_two_bad_boxes', 0)} "
              f"missed={row.get('missed_detection', 0)} one_sided={row.get('one_sided', 0)} "
              f"count_error={row.get('count_error', 0):+d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
