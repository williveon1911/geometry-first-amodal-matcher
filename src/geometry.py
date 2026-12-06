"""Pairwise cross-view geometry for orthographic two-view scenes.

All cameras are affine (orthographic): ``[u, v, 1]^T = P [X, Y, Z, 1]^T`` with a 3x4 ``P``.
Under orthographic projection the 2-D amodal box of a centrally symmetric object is centred on the
projection of the object's 3-D centre, so box centres triangulate almost exactly for true pairs
(median residual < 1 px on train GT). Box bottoms do not correspond to a single 3-D point, which is
why table-plane transfer of the bottom-centre is a weaker cue here than in a perspective setting.

Every function takes ``boxes`` as an ``(n, >=4)`` array of ``[x1, y1, x2, y2, ...]`` pixels.
"""
from __future__ import annotations

import numpy as np

ANCHORS = ("center", "bottom", "lower_left", "lower_right", "top")


def projection(camera: dict) -> np.ndarray:
    return np.asarray(camera["P_world_to_pixel"], dtype=float)


def anchor_points(boxes: np.ndarray, kind: str = "center") -> np.ndarray:
    boxes = np.asarray(boxes, dtype=float).reshape(-1, boxes.shape[-1] if len(boxes) else 4)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
    points = {
        "center": (xc, yc),
        "bottom": (xc, y2),
        "lower_left": (x1, y2),
        "lower_right": (x2, y2),
        "top": (xc, y1),
    }[kind]
    return np.stack(points, axis=1)


def pixel_to_table(points: np.ndarray, camera: dict) -> np.ndarray:
    """Back-project pixels onto the table plane z=0; returns world (x, y)."""
    plane = projection(camera)[:, [0, 1, 3]]
    if len(points) == 0:
        return np.empty((0, 2))
    world = np.linalg.solve(plane, np.c_[points, np.ones(len(points))].T).T
    return world[:, :2] / world[:, 2:]


def table_to_pixel(world_xy: np.ndarray, camera: dict) -> np.ndarray:
    plane = projection(camera)[:, [0, 1, 3]]
    if len(world_xy) == 0:
        return np.empty((0, 2))
    pixels = (plane @ np.c_[world_xy, np.ones(len(world_xy))].T).T
    return pixels[:, :2] / pixels[:, 2:]


def transfer_distance(boxes_a: np.ndarray, boxes_b: np.ndarray, cam_a: dict, cam_b: dict,
                      kind: str = "center") -> np.ndarray:
    """Symmetric table-plane transfer distance (pixels) between same-kind anchors of A and B boxes."""
    pa, pb = anchor_points(boxes_a, kind), anchor_points(boxes_b, kind)
    a_in_b = table_to_pixel(pixel_to_table(pa, cam_a), cam_b)
    b_in_a = table_to_pixel(pixel_to_table(pb, cam_b), cam_a)
    d_ab = np.linalg.norm(a_in_b[:, None] - pb[None], axis=2)
    d_ba = np.linalg.norm(pa[:, None] - b_in_a[None], axis=2)
    return (d_ab + d_ba) / 2


def triangulate_centers(boxes_a: np.ndarray, boxes_b: np.ndarray, cam_a: dict, cam_b: dict
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares 3-D point for every (A centre, B centre) pair.

    Returns ``(xyz, residual)`` with shapes ``(n, m, 3)`` and ``(n, m)``; the residual is the pixel
    norm of the 4-equation least-squares error (one redundant equation for affine cameras).
    """
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        return np.empty((n, m, 3)), np.empty((n, m))
    pa, pb = projection(cam_a), projection(cam_b)
    design = np.vstack((pa[:2, :3], pb[:2, :3]))
    pinv = np.linalg.pinv(design)
    rhs_a = anchor_points(boxes_a, "center") - pa[:2, 3]
    rhs_b = anchor_points(boxes_b, "center") - pb[:2, 3]
    rhs = np.concatenate((np.broadcast_to(rhs_a[:, None], (n, m, 2)),
                          np.broadcast_to(rhs_b[None], (n, m, 2))), axis=2)
    xyz = rhs @ pinv.T
    residual = np.linalg.norm(xyz @ design.T - rhs, axis=2)
    return xyz, residual


def epipolar_direction(cam_a: dict, cam_b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Unit pixel directions of the (parallel) epipolar lines in A and B for affine cameras."""
    pa, pb = projection(cam_a), projection(cam_b)
    design = np.vstack((pa[:2, :3], pb[:2, :3]))
    # Left null vector of the 4x3 design matrix gives the single epipolar constraint.
    u, _, _ = np.linalg.svd(design)
    null = u[:, -1]
    # Constraint: null[:2] . (pixel_a) + null[2:] . (pixel_b) = const; epipolar lines are orthogonal.
    da = np.array([-null[1], null[0]])
    db = np.array([-null[3], null[2]])
    return da / max(np.linalg.norm(da), 1e-12), db / max(np.linalg.norm(db), 1e-12)


def box_size_features(boxes: np.ndarray) -> np.ndarray:
    """Per-box (width, height, log area, log aspect) in pixels."""
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-3)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 1e-3)
    return np.stack([w, h, np.log(w * h), np.log(w / h)], axis=1)


def pair_geometry(boxes_a: np.ndarray, boxes_b: np.ndarray, cam_a: dict, cam_b: dict) -> dict[str, np.ndarray]:
    """All pairwise geometric quantities used by the cost functions and the learned matchers."""
    xyz, residual = triangulate_centers(boxes_a, boxes_b, cam_a, cam_b)
    out = {
        "tri_residual": residual,
        "tri_x": xyz[..., 0] if xyz.size else residual,
        "tri_y": xyz[..., 1] if xyz.size else residual,
        "tri_z": xyz[..., 2] if xyz.size else residual,
    }
    for kind in ANCHORS:
        out[f"transfer_{kind}"] = transfer_distance(boxes_a, boxes_b, cam_a, cam_b, kind)
    sa, sb = box_size_features(boxes_a), box_size_features(boxes_b)
    out["log_area_ratio"] = sa[:, None, 2] - sb[None, :, 2]
    out["log_aspect_a"] = np.broadcast_to(sa[:, None, 3], residual.shape)
    out["log_aspect_b"] = np.broadcast_to(sb[None, :, 3], residual.shape)
    return out


def geometry_cost(boxes_a: np.ndarray, boxes_b: np.ndarray, cam_a: dict, cam_b: dict,
                  anchors: tuple[str, ...] = ("center",), tri_weight: float = 10.0,
                  z_weight: float = 0.0, z_range: tuple[float, float] = (0.0, 0.15)) -> np.ndarray:
    """Hand-tuned geometric pair cost (pixels) used for the Phase 1 ablation.

    ``anchors`` selects which table-plane transfer distances are averaged; ``tri_weight`` scales the
    centre-triangulation residual; ``z_weight`` penalises (in pixels per centimetre) triangulated
    centres below the table or implausibly high above it.
    """
    geo = pair_geometry(boxes_a, boxes_b, cam_a, cam_b)
    cost = np.mean([geo[f"transfer_{k}"] for k in anchors], axis=0) if anchors else 0.0
    cost = cost + tri_weight * geo["tri_residual"]
    if z_weight:
        z = geo["tri_z"]
        outside = np.maximum(z_range[0] - z, 0) + np.maximum(z - z_range[1], 0)
        cost = cost + z_weight * 100.0 * outside
    return cost
