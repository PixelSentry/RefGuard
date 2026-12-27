# From four normal images to a heatmap

## Model construction

`init_detector` reads an MMEngine configuration and calls `MODELS.build`. The detector builds its backbone, probes, retriever and head from nested dictionaries. `DATASETS` and `METRICS` construct the evaluation components independently. Use trusted configuration files because Python configurations can execute code.

| Paper stage | Implementation | Shape or parameter in the paper configuration |
| --- | --- | --- |
| Native encoding | [DINOv2Prefix.forward](../refguard/models/backbones/dinov2.py) | 48 × 48 patches of 14 × 14 pixels, feature width 1,536 |
| Cross-reference model | [cross_reference](../refguard/models/task_modules/retrieval.py) | One match per other original image per anchor |
| Displacement response | [DisplacementProbes](../refguard/models/task_modules/probes.py) | Eight sign fields per axis, paired ±1 pixel shifts |
| Compact matching | [Int8Retriever](../refguard/models/task_modules/retrieval.py) | Two banks of 285,696 rows when rotation is enabled |
| Selective re-encoding | [DINOv2Prefix.shifted](../refguard/models/backbones/dinov2.py) | 288 queries with a (7, 7) pixel shift |
| Localization | [PatchFusionHead](../refguard/models/dense_heads/patch_head.py) | Native 48 × 48 and shifted 47 × 47 maps, fused at 96 × 96 |
| Image score | [calibration and log_prefix](../refguard/models/task_modules/retrieval.py) | 23 top-k means, each compared with its own held-out baseline |

## What gets fitted

After each selected block, patch tokens are taken from the residual stream. The two feature groups average blocks 23–29 and blocks 16 and 20, respectively. All block numbers are one-based. The class token and register tokens participate in attention only.

For each original patch, the other three images supply one residual each. Subtracting the sum of self-products from the outer product of the residual sum leaves the cross-products between different references. Positive eigenvalues of this matrix attenuate directions with recurring normal discrepancies. Rotation expands the retrieval bank only.

The displacement probes measure how consistently a direction responds to motion at its own patch. Opposite sign fields use the same image, so the paired difference cancels the original appearance. After projection, the aligned and total moments determine a quadratic weighting for the residual. Accumulation uses float64. The two groups' nonnegative energies are combined by geometric mean.

## Two outputs

**Screening.** The deep group supplies squared residuals on the native grid. A 2 × 2 mean with stride one and a two-cell crop give 43 × 43 values. Each log top-k mean is compared with a baseline fitted by leaving one original reference out and refitting the transform. The largest difference gives the image score.

**Localization.** The highest-scoring patch intersections receive a second encoding with cached native keys and values. Each selected site takes one quarter of the attention mass of each of its four native neighbors. Pair coverage controls the shifted contribution. The head restores the original mean before bilinear upsampling.

## Extending a component

Place a new module under `refguard/models`, register it with `@MODELS.register_module()` and export it in the package initializer. Inherit a configuration and override only the changed component. For example, to study a smaller query budget, create a file next to `refguard_g14_4shot.py` containing

```python
_base_ = ["./refguard_g14_4shot.py"]
model = dict(head=dict(sites=144))
```

This changes localization cost. Screening uses the native grid and therefore stays independent of that budget. The regression tests cover this separation.
