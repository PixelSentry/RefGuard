import functools
import json
import operator
from pathlib import Path

import numpy as np
import pytest
from mmengine.config import Config
from PIL import Image

from refguard.apis import init_detector
from refguard.evaluation import ranking
from tools.test import evaluate, summarize


def test_rank_ties():
    assert ranking([0, 0, 0, 0], [True, False, False, True]) == {"auroc": 50.0, "ap": 50.0}
    assert ranking([3, 1, 2, 0], [True, False, True, False]) == {"auroc": 100.0, "ap": 100.0}
    with pytest.raises(ValueError):
        ranking([1, 2], [0, 0])


def test_split_manifest():
    split = json.loads(Path("configs/refguard/supports.json").read_text(encoding="utf8"))
    assert {k: len(v) for k, v in split.items()} == {"km": 13, "visa": 12, "mvtec": 15}
    assert sum(row["queries"] for cats in split.values() for row in cats.values()) == 4668
    for cats in split.values():
        for row in cats.values():
            groups = row["panels"]
            assert len(groups) == 4 and all(len(g) == 4 for g in groups)
            files = functools.reduce(operator.iadd, groups, [])
            assert len(set(files)) == 16
            assert all(not Path(f).is_absolute() and ".." not in Path(f).parts for f in files)


def test_category_macro_and_panels():
    def row(panel, cat, n, v):
        return {
            "panel": panel,
            "dataset": "mvtec",
            "category": cat,
            "n": n,
            "image_auroc": v,
            "image_ap": v,
            "pixel_auroc": v,
            "pixel_ap": v,
        }

    rows = [row(1, "a", 2, 90), row(1, "b", 4, 50), row(2, "a", 2, 60), row(2, "b", 4, 40)]
    stats = summarize(rows)
    assert stats["mean"]["pixel_ap"] == 60
    assert stats["sample_std"]["pixel_ap"] == pytest.approx(np.sqrt(200))
    with pytest.raises(ValueError):
        summarize(rows[:-1])


@pytest.mark.parametrize("ds", ["mvtec", "km", "visa"])
def test_benchmark_episode(ds, tmp_path, images):
    folder = tmp_path / ds / "part"
    refs = [f"train/good/{i}.png" for i in range(4)]
    paths = refs + ["test/good/0.png", "test/dent/1.png"]
    for p, im in zip(paths, images):
        (folder / p).parent.mkdir(parents=True, exist_ok=True)
        im.save(folder / p)
    m = folder / "ground_truth/dent/1_mask.png"
    m.parent.mkdir(parents=True)
    mask = np.zeros((35, 37), dtype=np.uint8)
    mask[10:15, 10:15] = 255
    Image.fromarray(mask).save(m)
    if ds == "visa":
        split = tmp_path / ds / "split_csv/1cls.csv"
        split.parent.mkdir()
        split.write_text(
            "object,split,image,mask\npart,test,part/test/good/0.png,\n"
            "part,test,part/test/dent/1.png,part/ground_truth/dent/1_mask.png\n",
            encoding="utf8",
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({ds: {"part": {"queries": 2, "panels": [refs]}}}), encoding="utf8"
    )
    cfg = Config.fromfile("configs/refguard/refguard_tiny_smoke.py")
    cfg.test_dataset.root = str(tmp_path)
    cfg.test_dataset.manifest = str(manifest)
    model = init_detector(cfg, device="cpu")
    out = evaluate(cfg, model, ds, "part", 1)
    assert out["n"] == 2 and 0 <= out["pixel_ap"] <= 100
