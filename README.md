# Geometry-First Amodal Matcher

**CIE6004 Project 1** — Two-view amodal detection, cross-view association, and deduplicated object counting with an amodal YOLOv8s detector and orthographic triangulation.

> Geometry First: Two-View Amodal Detection, Association, and Counting with an Amodal Detector and Orthographic Triangulation  
> Wilson Chandra (124010005)

## Overview

Each scene shows 12–20 tabletop packages from two calibrated orthographic cameras separated by a wide baseline (70°–150°). The goal is to:

1. Detect **amodal** boxes (full object extent, including occluded parts) in both views  
2. Associate boxes that belong to the **same physical object**  
3. Count unique objects (one record per object)

Appearance matching fails when an object shows its front in one view and its back in the other. This project is **geometry-first**: fine-tune a detector on amodal boxes, then match with table-plane transfer and triangulation residuals under a global Hungarian assignment.

### Validation results (final system)

| Metric | Value |
|--------|------:|
| Detection F₁ | 0.985 |
| Association F₁ (primary) | **0.955** |
| Association F₁ given correct detections | 0.979 |
| Counting MAE | 0.20 |
| Exact-count accuracy | 0.805 |
| Detector mAP₅₀ / mAP₅₀:₉₅ | 0.993 / 0.926 |

Ablations show geometry drives association: triangulation alone 0.836, table-plane alone 0.905, both together 0.952. Appearance / graph terms add ≤ 0.003 on top of the best geometry.

## Pipeline

```text
Images A/B
    │
    ▼
YOLOv8s amodal detector (per view, independent)
    │  keep conf ≥ 0.5, NMS IoU 0.7
    ▼
Pair cost matrix
    • table-plane transfer (center + bottom anchors, z=0)
    • triangulation residual of box centers (λ_tri = 10)
    • log area ratio (λ_s = 4)
    • RGB/grey histogram cosine (λ_h = 18)
    │
    ▼
Hungarian assignment with reject (τ = 250)
    │
    ▼
Submission policy
    • matched pairs → two-sided records
    • unmatched boxes with conf ≥ 0.7 → one-sided records
    • never hallucinate a box in the other view
```

Boxes are never warped across views; every submitted box comes from the detector on that view. Camera parameters are used only for matching.

## Repository layout

```text
src/                 matching, geometry, detection, analysis
outputs/             cached detections, predictions, metrics, ablations
.gitignore
README.md
```

| Module | Role |
|--------|------|
| `src/prepare_yolo_dataset.py` | Convert course `train/` / `val/` amodal GT → YOLO format |
| `src/predict_pairs.py` | Detect + geometric / graph pairing end-to-end |
| `src/match_v2.py` | Configurable matcher for ablations (presets, anchors, costs) |
| `src/geometry.py` | Table-plane transfer and orthographic triangulation |
| `src/spatial_graph.py` | Appearance histograms and optional kNN graph refinement |
| `src/error_analysis.py` | Failure breakdown vs official IoU matching |
| `src/promote_best.py` | Promote a run into `outputs/v2/best/` |
| `src/visualize_predictions.py` | Visualize predictions / failures |

**Not included in this repo:** course datasets (`release/train|val|test`), YOLO weights, and Ultralytics training runs. Place those locally as described below.

## Requirements

- Python 3.10+
- PyTorch (CUDA recommended)
- Ultralytics YOLO (`ultralytics`)
- NumPy, SciPy, OpenCV

Environment used for the reported results:

- PyTorch 2.11 (CUDA 12.8)
- Ultralytics 8.4.178
- NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), Intel Core i9-14900HX

## Data setup

Obtain the CIE6004 Project 1 release and lay it out next to this code (or adjust paths):

```text
project_root/
  release/
    train/   # 1000 scenes, images + gt.json + cameras.json
    val/     # 200 scenes, images + gt.json + cameras.json
    test/    # images + cameras only
    tools/   # evaluate.py, protocol.py, ...
  src/
  outputs/
  yolo_dataset/          # created by prepare_yolo_dataset.py
  runs/.../weights/best.pt
  yolov8s.pt             # COCO-pretrained start weights
```

Rules followed for the report:

- Detector trained on **`train/` only**
- Hyperparameters / thresholds selected on **`val/`**
- No external images or labels; no test labels used for training or tuning

## Training the amodal detector

### 1. Build the YOLO dataset

```bash
python src/prepare_yolo_dataset.py --out yolo_dataset
```

This yields 2,000 images (1,000 scenes × views A/B) and 30,032 amodal boxes as a single class `object`. Images are symlinked by default (`--copy` to copy instead).

### 2. Fine-tune YOLOv8s

Reported run (`yolov8s_baseline-3`):

| Setting | Value |
|---------|-------|
| Base model | `yolov8s.pt` (COCO-pretrained) |
| Data | `yolo_dataset/data.yaml` (`train/` images only for training) |
| Image size | 512 × 512 |
| Epochs | 100 |
| Batch size | 16 |
| Patience | 20 |
| Optimizer | Ultralytics auto (SGD-like defaults: `lr0=0.01`, `lrf=0.01`, momentum 0.937, weight decay 5e-4) |
| Augmentation | Default Ultralytics (mosaic, scale, flip); mosaic closed for last 10 epochs |
| AMP | enabled |
| Seed | 0 (deterministic) |
| NMS IoU (val/infer) | 0.7 |
| Hardware | 1× RTX 5060 Laptop 8 GB |
| Wall time | ~25 minutes (~1492 s for 100 epochs) |

Example command:

```bash
yolo detect train \
  model=yolov8s.pt \
  data=yolo_dataset/data.yaml \
  epochs=100 \
  imgsz=512 \
  batch=16 \
  patience=20 \
  project=runs/amodal \
  name=yolov8s_baseline-3 \
  device=0 \
  seed=0 \
  deterministic=true \
  amp=true
```

Best weights used by the pipeline:

```text
runs/detect/runs/amodal/yolov8s_baseline-3/weights/best.pt
```

Because the regression target is the **amodal** box, the network learns to extend boxes behind occluders from context; no post-hoc box expansion is applied.

Detector validation (Ultralytics): mAP₅₀ ≈ 0.993, mAP₅₀:₉₅ ≈ 0.926.  
Official course metrics after matching: detection F₁ ≈ 0.985 (per-view ≈ 0.986 / 0.983).

## Inference and matching

### End-to-end (detect + match)

```bash
# Validation
python src/predict_pairs.py \
  --split val \
  --weights runs/detect/runs/amodal/yolov8s_baseline-3/weights/best.pt \
  --out outputs/val_predictions.json

# Test submission
python src/predict_pairs.py \
  --split test \
  --weights runs/detect/runs/amodal/yolov8s_baseline-3/weights/best.pt \
  --out outputs/predictions.json
```

Defaults: `--conf 0.5`, `--max-cost 250`, `--one-sided-conf 0.7`, `--imgsz 512`, `--nms-iou 0.7`.

### Matching ablations on cached detections (final config)

```bash
python src/match_v2.py \
  --split val \
  --preset v1 \
  --anchors center bottom \
  --name p1_best_v1_center_bottom \
  --with-test
```

Final cost terms:

| Term | Weight / setting |
|------|------------------|
| Anchors | center + bottom |
| Triangulation residual | λ_tri = 10 |
| Shape (log area ratio) | λ_s = 4 |
| Histogram | λ_h = 18 |
| Graph refinement | λ_g = 0.1 (optional; little gain once bottom anchor is used) |
| Reject threshold τ | 250 |
| Entry conf / one-sided conf | 0.5 / 0.7 |

Cached detections for reproducibility live under `outputs/shared/` and `outputs/v2/`. Best promoted artifacts: `outputs/v2/best/`.

### Evaluate (course tools)

```bash
python release/tools/evaluate.py \
  --pred outputs/v2/best/val_predictions.json \
  --gt release/val/gt.json
```

## Method summary

### Orthographic geometry

Each camera is affine: \(\mathbf{u} = M\mathbf{X} + \mathbf{t}\) from `P_world_to_pixel`.

- **Table-plane transfer** (\(Z=0\)): symmetric pixel distance after mapping anchors between views. Median GT center-transfer error ≈ 24 px (90th ≈ 46 px).
- **Triangulation residual**: least-squares reprojection residual of paired box centers. Median GT residual ≈ 0.7 px (90th ≈ 3.2 px). Alone it only constrains an epipolar line; table-plane transfer breaks ties.

### Assignment

Hungarian matching on an \((n{+}m)\times(n{+}m)\) matrix with private reject dummies so a pair forms only if cost \(C(i,j) < \tau\) and it does not block a cheaper global solution.

### Failure modes (validation)

| Error type | Count (final) |
|------------|--------------:|
| Correct associations | 2823 |
| Wrong pair (both boxes correct) | 61 |
| Missed GT boxes (A/B) | 156 (72/84) |
| One-sided records | 80 |

Missed detections now dominate remaining association errors. Dense clusters with nearly identical table positions / epipolar lines still cause occasional swaps.

## Outputs included

| Path | Contents |
|------|----------|
| `outputs/shared/` | Cached val/test detections |
| `outputs/v2/best/` | Final predictions + metrics |
| `outputs/v2/experiments.csv` | Ablation log |
| `outputs/geometry/`, `outputs/graph/`, … | Intermediate matcher variants |
<img width="2660" height="1870" alt="page_01" src="https://github.com/user-attachments/assets/0e707f9f-fe44-41d8-bca4-1609303a8fda" />
<img width="2520" height="1100" alt="scene_001200" src="https://github.com/user-attachments/assets/1c5a3150-570c-450c-803a-5d0ed4e00809" />


## Citation / course

CIE6004 Project 1. Pretrained detector: Ultralytics YOLOv8s (COCO). No other pretrained appearance model in the final system (histograms only).
