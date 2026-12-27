"""A support panel plus the complete test split of a single category."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from refguard.registry import DATASETS


@DATASETS.register_module()
class IndustrialEpisode:
    """Read local MVTec AD, VisA 1-class or extracted KM-IAD folders."""

    def __init__(self, root, manifest, dataset, category, panel):
        panels = json.loads(Path(manifest).read_text(encoding="utf8"))
        if dataset not in panels or category not in panels[dataset]:
            raise ValueError(f"Unknown dataset/category pair {dataset}/{category}")
        if panel not in (1, 2, 3, 4):
            raise ValueError("Use panel numbers 1 through 4")
        self.category = category
        self.dataset = dataset
        self.root = Path(root) / dataset
        info = panels[dataset][category]
        order = sorted(panels[dataset])
        self.previous = (
            0
            if dataset == "km"
            else sum(c != "transistor" for c in order[: order.index(category)])
        )
        self.references = [self.root / category / name for name in info["panels"][panel - 1]]
        if len(set(self.references)) != 4:
            raise ValueError("Invalid support panel")
        for ref in self.references:
            if not ref.is_file():
                raise FileNotFoundError(ref)
        self.samples = sorted(self._pairs(), key=lambda item: item[0].as_posix())
        if len(self.samples) != info["queries"]:
            raise ValueError(
                f"Expected {info['queries']} test images, found {len(self.samples)}"
            )
        queries = {p.resolve() for p, _ in self.samples}
        if len(queries) != len(self.samples) or queries.intersection(
            p.resolve() for p in self.references
        ):
            raise ValueError("Repeated query or overlap with the support set")

    def _pairs(self):
        if self.dataset == "visa":
            with (self.root / "split_csv" / "1cls.csv").open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                for row in csv.DictReader(stream):
                    if row["object"] == self.category and row["split"] == "test":
                        yield (
                            self.root / row["image"],
                            self.root / row["mask"] if row["mask"] else None,
                        )
        else:
            category = self.root / self.category
            for image in (category / "test").glob("*/*.png"):
                label = image.parent.name
                if label == "good":
                    yield image, None
                else:
                    mask = category / "ground_truth" / label / (image.stem + "_mask.png")
                    yield image, mask if mask.is_file() else mask.with_name(image.name)

    def mask(self, path, size):
        if path is None:
            return np.zeros((size, size), dtype=bool)
        with Image.open(path) as im:
            if self.dataset == "km":
                raw = np.asarray(im)
                if raw.ndim == 3:
                    raw = raw[:, :, :3].max(-1)
                grey = Image.fromarray((raw > 0).astype(np.uint8))
            else:
                grey = im.convert("L")
            return np.asarray(grey.resize((size, size), Image.Resampling.NEAREST)) > 0
