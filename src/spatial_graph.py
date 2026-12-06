"""Spatial-graph and appearance costs for two-view object association.

The implementation deliberately uses deterministic crop descriptors (colour and
intensity histograms) rather than external training data or a downloaded model.
This makes the matcher reproducible and keeps the detector/matcher ablation
focused on the supplied dataset.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def _safe_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x)
    return x / n if n > 1e-12 else np.zeros_like(x)


def crop_descriptor(image_path: str | Path, box: np.ndarray, padding: float = 0.15,
                     bins: int = 8) -> np.ndarray:
    """Return a normalized RGB/HSV-like colour and grayscale histogram for a box."""
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    x1, y1, x2, y2 = map(float, box[:4])
    w, h = x2 - x1, y2 - y1
    x1 = max(0, int(np.floor(x1 - padding * w)))
    y1 = max(0, int(np.floor(y1 - padding * h)))
    x2 = min(image.shape[1], int(np.ceil(x2 + padding * w)))
    y2 = min(image.shape[0], int(np.ceil(y2 + padding * h)))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(3 * bins + bins, dtype=np.float32)

    # RGB histograms are viewpoint-tolerant coarse cues; grayscale captures
    # packaging layout without relying on exact pixel alignment.
    feats = []
    for channel in range(3):
        feats.append(np.histogram(crop[..., channel], bins=bins, range=(0.0, 1.0), density=False)[0])
    gray = crop.mean(axis=2)
    feats.append(np.histogram(gray, bins=bins, range=(0.0, 1.0), density=False)[0])
    return _safe_normalize(np.concatenate(feats).astype(np.float32))


def appearance_features(image_path: str | Path, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0, 4 * 8), dtype=np.float32)
    return np.stack([crop_descriptor(image_path, b) for b in boxes])


def cosine_cost(features_a: np.ndarray, features_b: np.ndarray) -> np.ndarray:
    if len(features_a) == 0 or len(features_b) == 0:
        return np.empty((len(features_a), len(features_b)), dtype=np.float32)
    return np.clip(1.0 - features_a @ features_b.T, 0.0, 2.0)


def build_nodes(boxes: np.ndarray, confidences: np.ndarray, world_xy: np.ndarray,
                features: np.ndarray | None = None) -> list[dict]:
    """Create graph nodes with detector, geometric, shape, and appearance data."""
    nodes = []
    for i, box in enumerate(boxes):
        width, height = max(box[2] - box[0], 1e-6), max(box[3] - box[1], 1e-6)
        nodes.append({
            "index": i,
            "bbox": box,
            "confidence": float(confidences[i]),
            "center_px": np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]),
            "world_xy": world_xy[i],
            "width": width,
            "height": height,
            "area": width * height,
            "aspect_ratio": width / height,
            "feature": None if features is None else features[i],
        })
    return nodes


def build_knn_graph(nodes: list[dict], k: int = 4) -> list[list[tuple[int, dict]]]:
    """Build directed k-nearest-neighbour edges in approximate table coordinates."""
    graph = [[] for _ in nodes]
    if len(nodes) < 2:
        return graph
    positions = np.stack([n["world_xy"] for n in nodes])
    for i, node in enumerate(nodes):
        distances = np.linalg.norm(positions - positions[i], axis=1)
        neighbours = np.argsort(distances + np.eye(len(nodes))[i] * 1e9)[:k]
        for j in neighbours:
            delta = positions[j] - positions[i]
            graph[i].append((int(j), {
                "dx": float(delta[0]), "dy": float(delta[1]),
                "distance": float(np.linalg.norm(delta)),
            }))
    return graph


def graph_consistency_cost(nodes_a: list[dict], nodes_b: list[dict],
                           graph_a: list[list[tuple[int, dict]]],
                           graph_b: list[list[tuple[int, dict]]],
                           anchors: list[tuple[int, int]],
                           scale: float = 0.08) -> np.ndarray:
    """Score candidate pairs by preservation of relative neighbourhood distances.

    Each trusted anchor A_k<->B_l supplies a relative-vector check. The cost is
    robust to small projection errors and normalized to roughly [0, 1].
    """
    n, m = len(nodes_a), len(nodes_b)
    result = np.zeros((n, m), dtype=np.float32)
    if not anchors:
        return result
    pos_a = np.stack([x["world_xy"] for x in nodes_a])
    pos_b = np.stack([x["world_xy"] for x in nodes_b])
    for i in range(n):
        for j in range(m):
            errors = []
            for k, l in anchors:
                if k == i or l == j:
                    continue
                # Compare relative table positions; use a Huber-like penalty.
                delta = (pos_a[k] - pos_a[i]) - (pos_b[l] - pos_b[j])
                d = float(np.linalg.norm(delta)) / max(scale, 1e-6)
                errors.append(d if d <= 1.0 else 2.0 * np.sqrt(d) - 1.0)
            result[i, j] = float(np.mean(errors)) if errors else 0.0
    return result


def graph_edge_rank_cost(nodes_a: list[dict], nodes_b: list[dict],
                         graph_a: list[list[tuple[int, dict]]],
                         graph_b: list[list[tuple[int, dict]]],
                         assignment: list[tuple[int, int]]) -> np.ndarray:
    """Additional topology cue: compatible nearest-neighbour distance ranks."""
    n, m = len(nodes_a), len(nodes_b)
    result = np.zeros((n, m), dtype=np.float32)
    if not assignment:
        return result
    map_a = {i: j for i, j in assignment}
    map_b = {j: i for i, j in assignment}
    for i in range(n):
        a_neighbours = [j for j, _ in graph_a[i] if j in map_a]
        for j in range(m):
            b_neighbours = [i2 for i2, _ in graph_b[j] if i2 in map_b]
            overlap = len(set(a_neighbours) & {map_b[x] for x in b_neighbours})
            result[i, j] = 1.0 - overlap / max(len(a_neighbours), len(b_neighbours), 1)
    return result
