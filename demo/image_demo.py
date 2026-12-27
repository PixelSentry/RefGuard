"""Fit four clean images, then localize anomalies in a single RGB query."""

import argparse
import json
from pathlib import Path

import numpy as np
from mmengine.config import DictAction
from PIL import Image

from refguard.apis import fit_reference, inference_detector, init_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("image", type=Path)
    parser.add_argument("--references", type=Path, nargs=4, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("work_dirs/demo"))
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)
    args = parser.parse_args()
    if args.image.resolve() in {p.resolve() for p in args.references}:
        parser.error("Use a query outside the support set")
    model = init_detector(args.config, args.checkpoint, args.device, args.cfg_options)
    fit_reference(model, args.references, args.category)
    pred = inference_detector(model, args.image)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "heatmap.npy", pred.heatmap)
    np.save(out / "sites.npy", pred.indices)
    heat = pred.heatmap
    preview = (heat - heat.min()) / max(float(np.ptp(heat)), 1e-12)
    Image.fromarray((255 * preview).astype(np.uint8)).save(out / "preview.png")
    result = {"image_score": pred.score, "shape": list(heat.shape), "sites": len(pred.indices)}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
