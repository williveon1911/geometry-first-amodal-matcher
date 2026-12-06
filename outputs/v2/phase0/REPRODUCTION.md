# Phase 0 reproduction notes

The best v1 result (val association F1 0.943683) is reproduced **byte-for-byte** by the committed
source with its default matcher (graph matcher, which also includes the triangulation cost) on the
shared detection cache:

    python src/predict_pairs.py --split val  --cache outputs/shared/detections_val.json  --out outputs/v2/phase0/cli_graph_val.json
    python src/predict_pairs.py --split test --cache outputs/shared/detections_test.json --out outputs/v2/phase0/cli_graph_test.json

Both outputs are identical (`cmp`) to `outputs/triangulated/{val,test}_predictions.json`.
Defaults: conf 0.5, max_cost 250, one_sided_conf 0.7, tri_weight 10, lambda_graph 0.10,
lambda_appearance 18 (RGB/grey histograms), lambda_shape 4, kNN k=4, 3 refinement rounds.

The older `outputs/graph/` (0.9161) and `outputs/geometry/` (0.9046) results were produced from an
earlier detection cache (detection F1 0.9848 instead of 0.9851), so they are not comparable to the
0.9437 run. On the shared cache, `--matcher geometry` (triangulation + table transfer only, no
histogram/graph terms) gives association F1 0.937257.

Official metrics of the reproduced best v1 run:
- detection F1 0.9851422815411736
- association F1 0.943683409436834
- given-detection association F1 0.9674063800277393
- counting MAE 0.20, exact-count accuracy 0.805
