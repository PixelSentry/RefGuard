# Evaluation guide

## Checkpoint

Use a locally obtained [DINOv2](https://github.com/facebookresearch/dinov2) ViT-g/14 checkpoint with four register tokens. The model expects a flat state dictionary with `register_tokens`, `patch_embed.proj`, `blocks.*.mlp.w12` and `blocks.*.mlp.w3`. The implementation loads the first 29 blocks. The reference checkpoint SHA-256 is `746ecb8c6301c645c5c855be91687d274587d6e48fdaec4a729753160b34a283`.

The full model is intended for CUDA. The portable CPU smoke test uses a smaller model. Fitting the full bank needs substantially more memory than storing the final INT8 codes. Use `--cfg-options model.retriever.query_chunk=256 model.retriever.bank_chunk=2048` to reduce temporary search memory. This does not reduce the feature collection cost.

## Data layout

Supply datasets under one local root. The evaluator reads existing files and never downloads or extracts an archive. Paths are case sensitive on Linux.

```text
data/
  mvtec/
    bottle/
      train/good/*.png
      test/<defect-or-good>/*.png
      ground_truth/<defect>/*_mask.png
  visa/
    split_csv/1cls.csv
    <category>/Data/Images/Normal/
    <category>/Data/Images/Anomaly/
    <category>/Data/Masks/Anomaly/
  km/
    <category>/
      train/good/*.png
      test/<defect-or-good>/*.png
      ground_truth/<defect>/*_mask.png
```

VisA uses its one-class CSV and the paths in its image and mask columns. KM-IAD uses extracted files. The [manifest](../configs/refguard/supports.json) stores exactly four disjoint panels per category with filenames relative to that category. The sample order within a panel matters for the seeded augmentations.

## Commands

Run one MVTec AD category first.

```bash
python tools/test.py configs/refguard/refguard_g14_4shot.py \
    --checkpoint checkpoints/dinov2_vitg14_reg4_pretrain.pth \
    --data-root data --dataset mvtec --category bottle --panels 1 \
    --work-dir work_dirs/bottle
```

For all 40 categories and four panels, run

```bash
python tools/test.py configs/refguard/refguard_g14_4shot.py \
    --checkpoint checkpoints/dinov2_vitg14_reg4_pretrain.pth \
    --data-root data --dataset all --panels 1 2 3 4 \
    --work-dir work_dirs/all
```

Each run writes `metrics.json` to its work directory. Use different directories for different settings. The report includes image and pixel AP and AUROC for each category/panel. The evaluator pools all pixels in one category/panel, groups tied scores and weights categories equally. It averages over panels and reports sample standard deviations for multiple panels. There are 4,668 distinct test images and 18,672 evaluations. The evaluation uses Pillow bilinear interpolation of float maps and nearest-neighbor masks at 672 × 672. The single-image demo accepts arbitrary references; use this evaluator to reproduce panel order and rotation streams.

## Validation scope

- Synthetic CPU checks exercise fitting, prediction, saved checkpoint loading, all three dataset readers, and score aggregation.
- A CPU comparison on one MVTec AD image with the reference checkpoint matched the original 29-block encoder at all 2,304 native tokens and 288 fixed shifted sites. These checks used fixed site indices to isolate the two encoding paths.
- Numerical checks covered the cross-reference transform, probe weighting, INT8 bank encoding, prefix pooling and bilinear fusion. On the original saved predictions for all 160 category/panel pairs (18,672 evaluations), the four ranking metrics matched the archived scores within 1e-12 percentage points. This replay used stored score maps and image scores. It validates the evaluator separately from inference.
- The portable retriever reduces tiled scores in PyTorch. Its kernel choice, floating-point rounding and runtime may differ from the original CUDA deployment. The full accuracy and timing of this implementation have yet to be measured.
