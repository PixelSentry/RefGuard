"""Evaluate complete category/panel pairs and average classes equally."""

import argparse
import json
from pathlib import Path

import numpy as np
from mmengine.config import Config, DictAction

from refguard.apis import fit_reference, inference_detector, init_detector
from refguard.registry import DATASETS, METRICS


def summarize(rows):
    metrics = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap")
    panels = sorted({row["panel"] for row in rows})
    if not panels:
        raise ValueError("No results")
    groups = [[row for row in rows if row["panel"] == panel] for panel in panels]
    classes = [{(r["dataset"], r["category"]) for r in group} for group in groups]
    if any(len(c) != len(g) or c != classes[0] for c, g in zip(classes, groups)):
        raise ValueError("Panels must cover the same categories once each")
    scores = np.array([[[row[k] for k in metrics] for row in group] for group in groups])
    macro = scores.mean(axis=1)
    result = {"mean": dict(zip(metrics, macro.mean(0).tolist())), "categories": len(classes[0])}
    if len(groups) > 1:
        result["sample_std"] = dict(zip(metrics, macro.std(0, ddof=1).tolist()))
    return result


def evaluate(cfg, model, dataset, category, panel):
    episode = DATASETS.build(
        dict(cfg.test_dataset, dataset=dataset, category=category, panel=panel)
    )
    metric = METRICS.build(cfg.test_evaluator)
    fit_reference(model, episode.references, category, episode.previous)
    for path, mask in episode.samples:
        pred = inference_detector(model, path)
        metric.process(pred, episode.mask(mask, model.backbone.image_size), mask is not None)
    return dict(
        dataset=dataset,
        category=category,
        panel=panel,
        n=len(episode.samples),
        **metric.compute(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", choices=["mvtec", "visa", "km", "all"], required=True)
    parser.add_argument("--category", help="Omit to evaluate every category in a dataset")
    parser.add_argument("--panels", nargs="+", type=int, choices=range(1, 5), default=[1])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--work-dir", type=Path, default=Path("work_dirs/evaluation"))
    parser.add_argument("--cfg-options", nargs="+", action=DictAction)
    args = parser.parse_args()
    if args.category and args.dataset == "all":
        parser.error("Specify one dataset for a single category")
    if len(set(args.panels)) != len(args.panels):
        parser.error("Each panel may be selected only once")
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    cfg.test_dataset.root = args.data_root
    splits = json.loads(Path(cfg.test_dataset.manifest).read_text(encoding="utf8"))
    datasets = sorted(splits) if args.dataset == "all" else [args.dataset]
    model = init_detector(cfg, args.checkpoint, args.device)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel in args.panels:
        for ds in datasets:
            for cat in [args.category] if args.category else sorted(splits[ds]):
                row = evaluate(cfg, model, ds, cat, panel)
                rows.append(row)
                print(json.dumps(row), flush=True)
    report = {"summary": summarize(rows), "results": rows}
    (args.work_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
