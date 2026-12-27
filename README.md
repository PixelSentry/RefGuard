# RefGuard

**Few-Shot Industrial Anomaly Localization via Cross-Reference Residual Modeling and Selective Patch Re-encoding**

[中文说明](README_zh-CN.md) · [Method and implementation](docs/method.md) · [Evaluation guide](docs/evaluation.md) · [Paper configuration](configs/refguard/refguard_g14_4shot.py)

RefGuard fits a normal patch bank from **four defect-free images of one category**. For a new RGB image it returns an image-level anomaly score, a pixel heatmap and the indices of the patch intersections selected for a second pass. The encoder stays frozen.

```mermaid
flowchart LR
    S[Four normal images] --> P[Cross-reference transform]
    S --> W[Displacement probes]
    P --> B[INT8 reference banks]
    Q[Query image] --> V[Frozen ViT]
    V --> R[Matched residuals]
    B --> R
    R --> I[Calibrated image score]
    R --> G[Original response grid]
    W --> G
    G --> X[288 selected intersections]
    V -->|Cached keys and values| X
    X --> H[Coverage-normalized fusion]
    G --> H
    H --> M[Pixel heatmap]
```

## Quick start

Run the following commands at the repository root in a clean Python environment. Install a [PyTorch build](https://pytorch.org/get-started/locally/) for your hardware first if needed. The CPU check uses synthetic RGB images and a small random backbone.

```bash
python -m pip install -e ".[test]"
python tools/smoke_test.py
python -m pytest -q
```

Expected smoke result — `{"heatmap": [32, 32], "sites": 8, "finite": true}`. This tests the inference path only.

## Run on your images

Supply a local **DINOv2 ViT-g/14 with four registers** checkpoint. The implementation reads a flat PyTorch state dictionary and never downloads model weights or datasets. See the [checkpoint and dataset guide](docs/evaluation.md) for details.

```bash
python demo/image_demo.py configs/refguard/refguard_g14_4shot.py query.png \
    --checkpoint checkpoints/dinov2_vitg14_reg4_pretrain.pth \
    --references normal1.png normal2.png normal3.png normal4.png \
    --device cuda --out-dir work_dirs/demo
```

The raw `heatmap.npy` is a 672 × 672 float map. `sites.npy` stores 288 flattened indices into the 47 × 47 intersection grid. `result.json` contains the screening score. The contrast stretch in `preview.png` is only for viewing. A larger score indicates a stronger deviation from the normal references.

```python
from refguard.apis import fit_reference, inference_detector, init_detector

model = init_detector(
    "configs/refguard/refguard_g14_4shot.py",
    checkpoint="checkpoints/dinov2_vitg14_reg4_pretrain.pth",
    device="cuda",
)
fit_reference(model, ["normal1.png", "normal2.png", "normal3.png", "normal4.png"])
result = inference_detector(model, "query.png")
print(result.score, result.heatmap.shape)
```

Reuse the fitted model for subsequent queries of the same category. Fit again when the reference set changes. There is no optimizer or training schedule.

## Manuscript results

The numbers below come from the original four-panel evaluation. Each panel uses four normal images per category. Categories have equal weight.

| Dataset | Categories | Test images | Image AUROC (%) | Pixel AP (%) |
| --- | ---: | ---: | ---: | ---: |
| MVTec AD | 15 | 1,725 | 99.07 | 68.54 |
| VisA | 12 | 2,162 | 97.67 | 56.25 |
| KM-IAD | 13 | 781 | 96.14 | 44.01 |
| **All categories** | **40** | **4,668** | **97.70** | **56.88** |

The portable implementation uses tiled PyTorch search in place of the research CUDA reduction kernel. See [validation scope](docs/evaluation.md#validation-scope) for the comparisons performed. Full benchmark reproduction and GPU timing for this package remain outstanding.

## Repository layout

The project uses [MMEngine configuration inheritance](https://mmengine.readthedocs.io/en/latest/advanced_tutorials/config.html) and registries following the [MMDetection configuration layout](https://mmdetection.readthedocs.io/en/latest/user_guides/config.html).

| Path | Purpose |
| --- | --- |
| [configs](configs) | Base definitions, four-shot and offline configurations, support panels |
| [refguard/models](refguard/models) | Backbone, detector, matching, displacement probes and fusion |
| [refguard/apis](refguard/apis) | Initialization, reference fitting and prediction |
| [refguard/datasets](refguard/datasets) | Local industrial datasets and reference selection |
| [refguard/evaluation](refguard/evaluation) | Tie-aware AP and AUROC |
| [tools](tools) · [demo](demo) · [tests](tests) | Evaluation, single-image prediction and regression checks |

This repository contains core code and support filenames. The manuscript, training and test images, checkpoints, and raw experimental outputs are excluded. Third-party assets remain subject to their respective terms.
