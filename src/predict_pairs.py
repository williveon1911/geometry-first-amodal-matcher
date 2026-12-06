"""Run the amodal YOLO detector on both views and pair detections into predictions.json.

Pipeline per scene:
  1. Detect boxes independently in view A and view B (cached to disk).
  2. Keep boxes with confidence >= --conf.
  3. Pair cost combines bidirectional table-plane distance with a least-squares
     3D triangulation reprojection residual.
  4. Global one-to-one assignment (Hungarian) with a reject option: a pair is
     only formed when its cost is below --max-cost.
  5. Leftover boxes become one-sided records if confidence >= --one-sided-conf,
     otherwise they are dropped.

Usage:
    python src/predict_pairs.py --split val --out outputs/val_predictions.json
    python src/predict_pairs.py --split test --out outputs/predictions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from spatial_graph import (
    appearance_features, build_knn_graph, build_nodes, cosine_cost,
    graph_consistency_cost, graph_edge_rank_cost,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = PROJECT_ROOT / "release"
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs/detect/runs/amodal/yolov8s_baseline-3/weights/best.pt"


def detect_split(split: str, weights: Path, det_conf: float, nms_iou: float, imgsz: int, device: str,
                 cache: Path) -> dict[str, dict[str, list[list[float]]]]:
    """Return {pair_id: {"a": [[x1,y1,x2,y2,conf], ...], "b": [...]}}, reusing the cache when settings match."""
    settings = {"weights": str(weights.resolve()), "det_conf": det_conf, "nms_iou": nms_iou, "imgsz": imgsz}
    if cache.is_file():
        cached = json.loads(cache.read_text())
        if cached.get("settings") == settings:
            return cached["detections"]

    from ultralytics import YOLO

    manifest = json.loads((RELEASE_DIR / split / "manifest.json").read_text())["pairs"]
    model = YOLO(str(weights))
    jobs = [(pid, view, str(RELEASE_DIR / split / info[view]["image"]))
            for pid, info in manifest.items() for view in ("a", "b")]

    detections: dict[str, dict[str, list[list[float]]]] = {pid: {} for pid in manifest}
    batch = 32
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        results = model.predict([p for _, _, p in chunk], imgsz=imgsz, conf=det_conf, iou=nms_iou,
                                max_det=100, device=device, verbose=False)
        for (pid, view, _), res in zip(chunk, results):
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            detections[pid][view] = [[*map(float, b), float(c)] for b, c in zip(boxes, confs)]
        print(f"detected {min(start + batch, len(jobs))}/{len(jobs)} images", end="\r")
    print()

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"settings": settings, "detections": detections}))
    return detections


def table_plane_homography(cam_a: dict, cam_b: dict) -> np.ndarray:
    """Pixel-to-pixel map from view A to view B for points on the table plane z=0."""
    plane_a = np.asarray(cam_a["P_world_to_pixel"], dtype=float)[:, [0, 1, 3]]
    plane_b = np.asarray(cam_b["P_world_to_pixel"], dtype=float)[:, [0, 1, 3]]
    return plane_b @ np.linalg.inv(plane_a)


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = (h @ np.c_[pts, np.ones(len(pts))].T).T
    return p[:, :2] / p[:, 2:]


def centers(boxes: np.ndarray) -> np.ndarray:
    return np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]


def world_positions(boxes: np.ndarray, camera: dict) -> np.ndarray:
    """Back-project box centers to approximate table-plane world xy positions."""
    P = np.asarray(camera["P_world_to_pixel"], dtype=float)
    M = P[:, [0, 1, 3]]
    if len(boxes) == 0:
        return np.empty((0, 2), dtype=float)
    points = centers(boxes)
    world_h = np.linalg.solve(M, np.c_[points, np.ones(len(points))].T).T
    return world_h[:, :2] / world_h[:, 2:]


def triangulation_cost(boxes_a: np.ndarray, boxes_b: np.ndarray,
                      cam_a: dict, cam_b: dict) -> np.ndarray:
    """Return pairwise least-squares 3-D reprojection residuals in pixels.

    For each candidate A/B center pair, the first two rows of each affine
    camera matrix provide four equations in the three world coordinates:

        [P_a[:2, :3]] X = center_a - P_a[:2, 3]
        [P_b[:2, :3]] X = center_b - P_b[:2, 3]

    The least-squares solution is computed in batch using the pseudoinverse.
    The returned value is ``||A X - b||_2`` for every candidate pair.
    """
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=float)
    pa = np.asarray(cam_a["P_world_to_pixel"], dtype=float)
    pb = np.asarray(cam_b["P_world_to_pixel"], dtype=float)
    design = np.vstack((pa[:2, :3], pb[:2, :3]))
    pinv = np.linalg.pinv(design)
    ca, cb = centers(boxes_a), centers(boxes_b)
    rhs_a = ca - pa[:2, 3]
    rhs_b = cb - pb[:2, 3]
    rhs = np.concatenate(
        (np.broadcast_to(rhs_a[:, None, :], (n, m, 2)),
         np.broadcast_to(rhs_b[None, :, :], (n, m, 2))),
        axis=2,
    )
    xyz = rhs @ pinv.T
    residual = xyz @ design.T - rhs
    return np.linalg.norm(residual, axis=2)


def pair_cost(boxes_a: np.ndarray, boxes_b: np.ndarray, h_ab: np.ndarray,
              cam_a: dict, cam_b: dict, tri_weight: float = 10.0) -> np.ndarray:
    """Combine table-plane distance and scaled triangulation residual."""
    ca, cb = centers(boxes_a), centers(boxes_b)
    d_ab = np.linalg.norm(apply_h(h_ab, ca)[:, None] - cb[None], axis=2)
    d_ba = np.linalg.norm(ca[:, None] - apply_h(np.linalg.inv(h_ab), cb)[None], axis=2)
    table_cost = (d_ab + d_ba) / 2
    return table_cost + tri_weight * triangulation_cost(boxes_a, boxes_b, cam_a, cam_b)


def assign_with_reject(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian matching where leaving a box unmatched costs max_cost/2 per side."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    big = 1e9
    full = np.zeros((n + m, m + n))
    full[:n, :m] = cost
    full[:n, m:] = big
    full[n:, :m] = big
    full[np.arange(n), m + np.arange(n)] = max_cost / 2
    full[n + np.arange(m), np.arange(m)] = max_cost / 2
    rows, cols = linear_sum_assignment(full)

    pairs = [(r, c) for r, c in zip(rows, cols) if r < n and c < m]
    matched_a = {r for r, _ in pairs}
    matched_b = {c for _, c in pairs}
    return pairs, [i for i in range(n) if i not in matched_a], [j for j in range(m) if j not in matched_b]


def clip_box(box: np.ndarray, size: float = 512.0) -> list[float] | None:
    x1, y1, x2, y2 = (float(min(max(v, 0.0), size)) for v in box[:4])
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def build_predictions(detections: dict, cameras: dict, conf: float, max_cost: float,
                      one_sided_conf: float, matcher: str = "graph", lambda_graph: float = 0.10,
                      tri_weight: float = 10.0, lambda_appearance: float = 18.0,
                      lambda_shape: float = 4.0,
                      image_root: Path = RELEASE_DIR) -> dict[str, list[dict]]:
    predictions: dict[str, list[dict]] = {}
    for pid, views in detections.items():
        dets_a = np.array([d for d in views.get("a", []) if d[4] >= conf]).reshape(-1, 5)
        dets_b = np.array([d for d in views.get("b", []) if d[4] >= conf]).reshape(-1, 5)

        h_ab = table_plane_homography(cameras[pid]["a"], cameras[pid]["b"])
        cost = pair_cost(dets_a[:, :4], dets_b[:, :4], h_ab,
                         cameras[pid]["a"], cameras[pid]["b"], tri_weight=tri_weight)
        if matcher == "graph" and len(dets_a) and len(dets_b):
            split_dir = image_root / current_split
            image_a = split_dir / f"images/{pid}_a.png"
            image_b = split_dir / f"images/{pid}_b.png"
            wa = world_positions(dets_a[:, :4], cameras[pid]["a"])
            wb = world_positions(dets_b[:, :4], cameras[pid]["b"])
            fa = appearance_features(image_a, dets_a[:, :4])
            fb = appearance_features(image_b, dets_b[:, :4])
            nodes_a = build_nodes(dets_a[:, :4], dets_a[:, 4], wa, fa)
            nodes_b = build_nodes(dets_b[:, :4], dets_b[:, 4], wb, fb)
            graph_a = build_knn_graph(nodes_a, k=4)
            graph_b = build_knn_graph(nodes_b, k=4)
            cost = cost + lambda_appearance * cosine_cost(fa, fb)
            # Box shape is a weak cue because viewpoint changes apparent size.
            area_a = np.maximum(dets_a[:, 2] - dets_a[:, 0], 1e-6) * np.maximum(dets_a[:, 3] - dets_a[:, 1], 1e-6)
            area_b = np.maximum(dets_b[:, 2] - dets_b[:, 0], 1e-6) * np.maximum(dets_b[:, 3] - dets_b[:, 1], 1e-6)
            cost += lambda_shape * np.abs(np.log(area_a[:, None] / area_b[None, :]))
            pairs, _, _ = assign_with_reject(cost, max_cost)
            for _ in range(3):
                anchors = [(i, j) for i, j in pairs if cost[i, j] < max_cost * 0.65]
                graph_cost = graph_consistency_cost(nodes_a, nodes_b, graph_a, graph_b, anchors)
                topology_cost = graph_edge_rank_cost(nodes_a, nodes_b, graph_a, graph_b, pairs)
                refined = cost + lambda_graph * graph_cost + 2.0 * lambda_graph * topology_cost
                new_pairs, _, _ = assign_with_reject(refined, max_cost)
                cost, pairs = refined, new_pairs
                if set(pairs) == set(anchors):
                    break
            pairs, left_a, left_b = assign_with_reject(cost, max_cost)
        else:
            pairs, left_a, left_b = assign_with_reject(cost, max_cost)

        records = []
        for i, j in pairs:
            box_a, box_b = clip_box(dets_a[i]), clip_box(dets_b[j])
            if box_a is not None or box_b is not None:
                records.append({"bbox_a": box_a, "bbox_b": box_b})
        for i in left_a:
            if dets_a[i, 4] >= one_sided_conf and (box := clip_box(dets_a[i])) is not None:
                records.append({"bbox_a": box, "bbox_b": None})
        for j in left_b:
            if dets_b[j, 4] >= one_sided_conf and (box := clip_box(dets_b[j])) is not None:
                records.append({"bbox_a": None, "bbox_b": box})
        predictions[pid] = records
    return predictions


current_split = "val"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None,
                        help="detection cache path (default: outputs/detections_<split>.json)")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="0")
    parser.add_argument("--nms-iou", type=float, default=0.7, help="YOLO NMS IoU threshold")
    parser.add_argument("--det-conf", type=float, default=0.05, help="lowest confidence kept in the detection cache")
    parser.add_argument("--conf", type=float, default=0.5, help="confidence needed to enter matching")
    parser.add_argument("--max-cost", type=float, default=250.0, help="max pair cost (pixels) to accept a match")
    parser.add_argument("--one-sided-conf", type=float, default=0.7,
                        help="confidence needed to keep an unmatched box as a one-sided record (>1 disables)")
    parser.add_argument("--matcher", choices=("geometry", "graph"), default="graph")
    parser.add_argument("--lambda-graph", type=float, default=0.10)
    parser.add_argument("--tri-weight", type=float, default=10.0,
                        help="weight for least-squares triangulation reprojection residual")
    args = parser.parse_args()

    out = args.out or PROJECT_ROOT / "outputs" / f"{args.split}_predictions.json"
    cache = args.cache or PROJECT_ROOT / "outputs" / f"detections_{args.split}.json"

    detections = detect_split(args.split, args.weights, args.det_conf, args.nms_iou, args.imgsz, args.device, cache)
    cameras = json.loads((RELEASE_DIR / args.split / "cameras.json").read_text())
    global current_split
    current_split = args.split
    predictions = build_predictions(detections, cameras, args.conf, args.max_cost, args.one_sided_conf,
                                    matcher=args.matcher, lambda_graph=args.lambda_graph,
                                    tri_weight=args.tri_weight)

    manifest = json.loads((RELEASE_DIR / args.split / "manifest.json").read_text())["pairs"]
    predictions = {pid: predictions.get(pid, []) for pid in manifest}

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(predictions, indent=1))
    n_records = sum(len(v) for v in predictions.values())
    print(f"wrote {out} ({len(predictions)} scenes, {n_records} records, {n_records / len(predictions):.2f} per scene)")


if __name__ == "__main__":
    main()
