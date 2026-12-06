"""v2 cross-view matching pipeline with pluggable pair costs.

Builds one cost matrix per scene from configurable terms, solves a global one-to-one assignment with
a reject option, and writes predictions in the official format. With the default ``--preset v1``
settings it reproduces the best v1 result (graph matcher, val association F1 0.943683).

Cost terms (all optional, summed):
  geometry     mean table-plane transfer distance over ``--anchors`` + ``--tri-weight`` * triangulation
               residual (+ optional height penalty)
  histogram    ``--lambda-hist`` * cosine distance of RGB/grey crop histograms (v1 appearance)
  dino         ``--lambda-dino`` * cosine distance of cached DINOv2 region features (Phase 2)
  shape        ``--lambda-shape`` * |log area ratio|
  graph        iterative kNN-graph consistency refinement (v1), weight ``--lambda-graph``
  learned      ``--scorer gbm|transformer``: cost = -log(p) from a trained matcher (Phase 3)

Usage:
  python src/match_v2.py --split val --preset v1 --name v1_repro
  python src/match_v2.py --split val --anchors bottom --name p1_bottom
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import shlex
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = PROJECT_ROOT / "release"
V2_DIR = PROJECT_ROOT / "outputs" / "v2"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(RELEASE_DIR / "tools"))

import geometry  # noqa: E402
import spatial_graph as sg  # noqa: E402
from predict_pairs import assign_with_reject, clip_box, world_positions  # noqa: E402

DEFAULT_CACHES = {
    "train": V2_DIR / "cache" / "detections_train.json",
    "val": PROJECT_ROOT / "outputs" / "shared" / "detections_val.json",
    "test": PROJECT_ROOT / "outputs" / "shared" / "detections_test.json",
}


@dataclass
class Scene:
    pid: str
    split: str
    boxes: dict[str, np.ndarray]      # view -> (n, 4)
    conf: dict[str, np.ndarray]       # view -> (n,)
    index: dict[str, np.ndarray]      # view -> index into the detection cache list
    cams: dict[str, dict]

    def image(self, view: str) -> Path:
        return RELEASE_DIR / self.split / "images" / f"{self.pid}_{view}.png"


@dataclass
class Config:
    conf: float = 0.5
    max_cost: float = 250.0
    one_sided_conf: float = 0.7
    anchors: tuple[str, ...] = ("center",)
    tri_weight: float = 10.0
    z_weight: float = 0.0
    lambda_hist: float = 18.0
    lambda_dino: float = 0.0
    dino_key: str = "box"
    lambda_shape: float = 4.0
    lambda_graph: float = 0.10
    graph: bool = True
    scorer: str = "none"
    scorer_path: str = ""
    prob_floor: float = 1e-4
    extra: dict = field(default_factory=dict)


def load_split(split: str, cache: Path | None = None, conf: float = 0.0) -> list[Scene]:
    cache = Path(cache or DEFAULT_CACHES[split])
    detections = json.loads(cache.read_text())["detections"]
    cameras = json.loads((RELEASE_DIR / split / "cameras.json").read_text())
    manifest = json.loads((RELEASE_DIR / split / "manifest.json").read_text())["pairs"]
    scenes = []
    for pid in manifest:
        boxes, confs, index = {}, {}, {}
        for view in ("a", "b"):
            dets = np.asarray(detections.get(pid, {}).get(view, []), dtype=float).reshape(-1, 5)
            keep = np.flatnonzero(dets[:, 4] >= conf)
            boxes[view], confs[view], index[view] = dets[keep, :4], dets[keep, 4], keep
        scenes.append(Scene(pid, split, boxes, confs, index, cameras[pid]))
    return scenes


def load_gt(split: str) -> dict | None:
    path = RELEASE_DIR / split / "gt.json"
    return json.loads(path.read_text()) if path.is_file() else None


@functools.lru_cache(maxsize=4)
def _image_array(path: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def histogram_features(scene: Scene, view: str, padding: float = 0.15, bins: int = 8) -> np.ndarray:
    """Same descriptor as ``spatial_graph.crop_descriptor`` but with the image decoded once."""
    image = _image_array(str(scene.image(view)))
    out = []
    for box in scene.boxes[view]:
        x1, y1, x2, y2 = map(float, box[:4])
        w, h = x2 - x1, y2 - y1
        x1 = max(0, int(np.floor(x1 - padding * w)))
        y1 = max(0, int(np.floor(y1 - padding * h)))
        x2 = min(image.shape[1], int(np.ceil(x2 + padding * w)))
        y2 = min(image.shape[0], int(np.ceil(y2 + padding * h)))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            out.append(np.zeros(4 * bins, dtype=np.float32))
            continue
        feats = [np.histogram(crop[..., c], bins=bins, range=(0.0, 1.0))[0] for c in range(3)]
        feats.append(np.histogram(crop.mean(axis=2), bins=bins, range=(0.0, 1.0))[0])
        out.append(sg._safe_normalize(np.concatenate(feats).astype(np.float32)))
    return np.stack(out) if out else np.empty((0, 4 * bins), dtype=np.float32)


class FeatureStore:
    """Lazy loader for Phase 2 region features: ``outputs/v2/features/{split}_{model}.npz``."""

    def __init__(self, model: str):
        self.model = model
        self._data: dict[str, dict] = {}

    def split(self, split: str) -> dict:
        if split not in self._data:
            path = V2_DIR / "features" / f"{split}_{self.model}.npz"
            with np.load(path, allow_pickle=False) as data:
                self._data[split] = {k: data[k] for k in data.files}
        return self._data[split]

    def get(self, scene: Scene, view: str, key: str) -> np.ndarray:
        data = self.split(scene.split)
        name = f"det|{scene.pid}|{view}|{key}"
        feats = data[name].astype(np.float32)
        feats = feats[scene.index[view]]
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        return feats / np.maximum(norms, 1e-12)


def base_cost(scene: Scene, cfg: Config, store: FeatureStore | None = None) -> np.ndarray:
    ba, bb = scene.boxes["a"], scene.boxes["b"]
    cam_a, cam_b = scene.cams["a"], scene.cams["b"]
    cost = geometry.geometry_cost(ba, bb, cam_a, cam_b, anchors=cfg.anchors, tri_weight=cfg.tri_weight,
                                  z_weight=cfg.z_weight)
    if cfg.lambda_hist:
        cost = cost + cfg.lambda_hist * sg.cosine_cost(histogram_features(scene, "a"), histogram_features(scene, "b"))
    if cfg.lambda_dino:
        fa, fb = store.get(scene, "a", cfg.dino_key), store.get(scene, "b", cfg.dino_key)
        cost = cost + cfg.lambda_dino * np.clip(1.0 - fa @ fb.T, 0.0, 2.0)
    if cfg.lambda_shape:
        size_a, size_b = geometry.box_size_features(ba), geometry.box_size_features(bb)
        cost = cost + cfg.lambda_shape * np.abs(size_a[:, None, 2] - size_b[None, :, 2])
    return cost


def graph_refine(scene: Scene, cost: np.ndarray, cfg: Config) -> np.ndarray:
    """v1 iterative graph refinement (same rule as ``predict_pairs.build_predictions``)."""
    ba, bb = scene.boxes["a"], scene.boxes["b"]
    wa, wb = world_positions(ba, scene.cams["a"]), world_positions(bb, scene.cams["b"])
    nodes_a = sg.build_nodes(ba, scene.conf["a"], wa)
    nodes_b = sg.build_nodes(bb, scene.conf["b"], wb)
    graph_a, graph_b = sg.build_knn_graph(nodes_a, k=4), sg.build_knn_graph(nodes_b, k=4)
    pairs, _, _ = assign_with_reject(cost, cfg.max_cost)
    for _ in range(3):
        anchors = [(i, j) for i, j in pairs if cost[i, j] < cfg.max_cost * 0.65]
        graph_cost = sg.graph_consistency_cost(nodes_a, nodes_b, graph_a, graph_b, anchors)
        topology_cost = sg.graph_edge_rank_cost(nodes_a, nodes_b, graph_a, graph_b, pairs)
        refined = cost + cfg.lambda_graph * graph_cost + 2.0 * cfg.lambda_graph * topology_cost
        new_pairs, _, _ = assign_with_reject(refined, cfg.max_cost)
        cost, pairs = refined, new_pairs
        if set(pairs) == set(anchors):
            break
    return cost


def scene_cost(scene: Scene, cfg: Config, store=None, scorer=None) -> np.ndarray:
    n, m = len(scene.boxes["a"]), len(scene.boxes["b"])
    if n == 0 or m == 0:
        return np.empty((n, m))
    if scorer is not None:
        prob = scorer.predict_scene(scene)
        return -np.log(np.clip(prob, cfg.prob_floor, 1.0))
    cost = base_cost(scene, cfg, store)
    if cfg.graph:
        cost = graph_refine(scene, cost, cfg)
    return cost


def records_from_assignment(scene: Scene, pairs, left_a, left_b, cfg: Config) -> list[dict]:
    da = np.c_[scene.boxes["a"], scene.conf["a"]]
    db = np.c_[scene.boxes["b"], scene.conf["b"]]
    records = []
    for i, j in pairs:
        box_a, box_b = clip_box(da[i]), clip_box(db[j])
        if box_a is not None or box_b is not None:
            records.append({"bbox_a": box_a, "bbox_b": box_b})
    for i in left_a:
        if da[i, 4] >= cfg.one_sided_conf and (box := clip_box(da[i])) is not None:
            records.append({"bbox_a": box, "bbox_b": None})
    for j in left_b:
        if db[j, 4] >= cfg.one_sided_conf and (box := clip_box(db[j])) is not None:
            records.append({"bbox_a": None, "bbox_b": box})
    return records


def predict(scenes: list[Scene], cfg: Config, store=None, scorer=None) -> dict[str, list[dict]]:
    predictions = {}
    for scene in scenes:
        cost = scene_cost(scene, cfg, store, scorer)
        pairs, left_a, left_b = assign_with_reject(cost, cfg.max_cost)
        predictions[scene.pid] = records_from_assignment(scene, pairs, left_a, left_b, cfg)
    return predictions


def official_metrics(predictions: dict, split: str = "val") -> dict:
    from evaluate import evaluate
    gt = load_gt(split)
    manifest = json.loads((RELEASE_DIR / split / "manifest.json").read_text())
    return evaluate(predictions, gt, manifest)


def summary(metrics: dict) -> dict:
    return {
        "det_f1": metrics["detection"]["f1"],
        "assoc_f1": metrics["association"]["f1"],
        "assoc_given_det_f1": metrics["association"]["given_detection"]["f1"],
        "count_mae": metrics["counting"]["mae"],
        "exact_count_acc": metrics["counting"]["exact_count_accuracy"],
    }


def log_experiment(name: str, metrics: dict, notes: str, command: str) -> None:
    path = V2_DIR / "experiments.csv"
    fields = ["name", "det_f1", "assoc_f1", "assoc_given_det_f1", "count_mae", "exact_count_acc", "notes", "command"]
    new = not path.is_file()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow({"name": name, **summary(metrics), "notes": notes, "command": command})


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def load_scorer(kind: str, path: str):
    if kind == "gbm":
        from train_matcher import GBMScorer
        return GBMScorer.load(path)
    if kind == "transformer":
        from matcher_model import TransformerScorer
        return TransformerScorer.load(path)
    return None


def parse_args(argv=None) -> tuple[argparse.Namespace, Config]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--name", required=True, help="experiment name; outputs go to outputs/v2/runs/<name>/")
    p.add_argument("--notes", default="")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--with-test", action="store_true",
                   help="after val, run the identical config on test (no tuning on test)")
    p.add_argument("--preset", choices=("v1", "geometry"), default="v1",
                   help="v1 = best v1 graph matcher; geometry = geometry-only costs")
    p.add_argument("--conf", type=float)
    p.add_argument("--max-cost", type=float)
    p.add_argument("--one-sided-conf", type=float)
    p.add_argument("--anchors", nargs="*", choices=geometry.ANCHORS)
    p.add_argument("--tri-weight", type=float)
    p.add_argument("--z-weight", type=float)
    p.add_argument("--lambda-hist", type=float)
    p.add_argument("--lambda-dino", type=float)
    p.add_argument("--dino-model", default="dinov2_vitl14_reg")
    p.add_argument("--dino-key", default=None)
    p.add_argument("--lambda-shape", type=float)
    p.add_argument("--lambda-graph", type=float)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--scorer", choices=("none", "gbm", "transformer"), default="none")
    p.add_argument("--scorer-path", default="")
    args = p.parse_args(argv)

    cfg = Config()
    if args.preset == "geometry":
        cfg.lambda_hist = cfg.lambda_shape = 0.0
        cfg.graph = False
    overrides = {
        "conf": args.conf, "max_cost": args.max_cost, "one_sided_conf": args.one_sided_conf,
        "tri_weight": args.tri_weight, "z_weight": args.z_weight, "lambda_hist": args.lambda_hist,
        "lambda_dino": args.lambda_dino, "dino_key": args.dino_key, "lambda_shape": args.lambda_shape,
        "lambda_graph": args.lambda_graph,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    if args.anchors is not None:
        cfg.anchors = tuple(args.anchors)
    if args.no_graph:
        cfg.graph = False
    cfg.scorer, cfg.scorer_path = args.scorer, args.scorer_path
    return args, cfg


def main(argv=None) -> None:
    args, cfg = parse_args(argv)
    command = "python src/match_v2.py " + " ".join(shlex.quote(a) for a in (argv or sys.argv[1:]))
    scenes = load_split(args.split, args.cache, conf=cfg.conf)
    store = FeatureStore(args.dino_model) if cfg.lambda_dino else None
    scorer = load_scorer(cfg.scorer, cfg.scorer_path)
    predictions = predict(scenes, cfg, store, scorer)

    out_dir = V2_DIR / "runs" / args.name
    save_json(out_dir / f"{args.split}_predictions.json", predictions)
    save_json(out_dir / "config.json", {"command": command, **asdict(cfg)})
    n = sum(len(v) for v in predictions.values())
    print(f"wrote {out_dir}/{args.split}_predictions.json ({len(predictions)} scenes, {n} records)")
    if load_gt(args.split) is not None and args.split != "train":
        metrics = official_metrics(predictions, args.split)
        save_json(out_dir / f"{args.split}_metrics.json", metrics)
        s = summary(metrics)
        print("  ".join(f"{k}={v:.4f}" for k, v in s.items()))
        if not args.no_log and args.split == "val":
            log_experiment(args.name, metrics, args.notes, command)
    if args.with_test and args.split == "val":
        test_scenes = load_split("test", None, conf=cfg.conf)
        test_predictions = predict(test_scenes, cfg, store, scorer)
        save_json(out_dir / "test_predictions.json", test_predictions)
        n = sum(len(v) for v in test_predictions.values())
        print(f"wrote {out_dir}/test_predictions.json ({len(test_predictions)} scenes, {n} records)")


if __name__ == "__main__":
    main()
