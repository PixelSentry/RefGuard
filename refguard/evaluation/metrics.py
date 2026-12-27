"""Tie-aware ranking metrics, returned as percentages."""

import numpy as np

from refguard.registry import METRICS


def ranking(scores, labels):
    """Group equal scores, using half credit for ties in AUROC."""
    values = np.asarray(scores)
    foreground = np.asarray(labels, dtype=bool)
    if values.shape != foreground.shape or not np.isfinite(values).all():
        raise ValueError("Expected finite scores aligned with labels")
    positives = values[foreground]
    negatives = values[~foreground]
    if not positives.size or not negatives.size:
        raise ValueError("Both positive and negative examples are required")
    pos, count = np.unique(positives, return_counts=True)
    negatives.sort()
    below = negatives.searchsorted(pos, "left")
    through = negatives.searchsorted(pos, "right")
    tp = count[::-1].cumsum()[::-1]
    fp = len(negatives) - below
    auc = np.sum((below + through) * count) / (2 * len(negatives) * len(positives))
    ap = np.sum((tp / (tp + fp)) * count) / len(positives)
    return {"auroc": float(100 * auc), "ap": float(100 * ap)}


@METRICS.register_module()
class LocalizationMetric:
    """One category and one reference panel. Pool pixels across all queries."""

    def __init__(self):
        self.scores = []
        self.targets = []
        self.maps = []
        self.masks = []

    def process(self, prediction, mask, anomalous):
        if prediction.heatmap.shape != mask.shape:
            raise ValueError("Prediction and mask resolutions differ")
        self.scores.append(prediction.score)
        self.targets.append(anomalous)
        self.maps.append(prediction.heatmap)
        self.masks.append(mask)

    def compute(self):
        image = ranking(self.scores, self.targets)
        pixel = ranking(self.maps, self.masks)
        return {
            "image_auroc": image["auroc"],
            "image_ap": image["ap"],
            "pixel_auroc": pixel["auroc"],
            "pixel_ap": pixel["ap"],
        }
