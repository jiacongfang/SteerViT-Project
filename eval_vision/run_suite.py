#!/usr/bin/env python3
"""Run local vision benchmarks with one frozen SteerViT checkpoint."""

import argparse
import importlib
import json
import math
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Support both `python -m eval_vision.run_suite` and direct script execution.
ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from eval_vision.data import Benchmarks, Unavailable
from eval_vision.model_wrapper import MODES, VisionModel

TASK_ASSETS = {
    "core": (("core",),),
    "mosaic": (("voc2012", "mosaic"),),
    "fg_cls": (("waterbirds",), ("stanford_cars",), ("imagewoof",)),
    "dense_knn": (("ade20k",), ("cityscapes",)),
    "mvtec": (("mvtec_ad", "mvtec"),),
    "referring_val": (("referring_val",),),
    "pods": (("pods",),),
    "open_core": (("core",), ("open_core_pairs.jsonl", "open_core")),
    "grefcoco": (("grefcoco",),),
    "spair71k": (("spair71k",),),
    "davis_vos": (("davis2017", "davis_vos"),),
    "camo": (("camo",),),
    "paco_parts": (("partimagenet", "part_imagenet"), ("paco", "paco_parts")),
    "genecis": (("genecis",),),
}
AUDITED = {"referring_val", "grefcoco", "paco_parts", "genecis"}


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/steervit_dinov2_base.pth"))
    parser.add_argument("--model-class", help="Optional alternate from_pretrained loader as module:Class")
    parser.add_argument("--mode", choices=MODES, default="steered")
    parser.add_argument("--tasks", default="all", help="Comma-separated task modules, or all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval_vision/results")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data_benchmarks")
    parser.add_argument("--batch-size", type=positive, default=8)
    parser.add_argument("--gate-factor", type=float, default=0.6)
    parser.add_argument("--cfg-alpha", type=float, default=0.3)
    parser.add_argument("--max-samples", type=positive, help="Bound task units for a smoke run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--presence-fallback", choices=("max_logit", "neg_entropy"), default="max_logit")
    parser.add_argument("--dry-run", action="store_true", help="Check assets and run overlap audits without inference")
    parser.add_argument("--probe-epochs", type=positive, default=300)
    parser.add_argument("--knn-config", choices=("stratified", "full"), default="stratified")
    parser.add_argument("--knn-train-images", type=positive, default=24)
    parser.add_argument("--knn-val-images", type=positive, default=24)
    parser.add_argument("--knn-bank-patches", type=positive, default=4096)
    parser.add_argument("--knn-k", type=positive, default=10)
    parser.add_argument("--mvtec-pixel-size", type=positive, default=256)
    parser.add_argument("--davis-window", type=positive, default=7)
    parser.add_argument("--davis-radius", type=positive, default=12)
    parser.add_argument("--davis-topk", type=positive, default=7)
    parser.add_argument("--davis-prompts", type=Path, help="Optional JSON mapping video names to object prompts")
    parser.add_argument("--spair-part-prompts", type=Path,
                        help="Optional JSON mapping categories and keypoint IDs to part names")
    parser.add_argument("--pods-descriptions", type=Path, help="Optional JSON mapping instance labels to descriptions")
    args = parser.parse_args(argv)
    if args.tasks == "all":
        args.tasks = list(TASK_ASSETS)
    else:
        args.tasks = list(dict.fromkeys(name.strip() for name in args.tasks.split(",") if name.strip()))
        unknown = set(args.tasks) - TASK_ASSETS.keys()
        if not args.tasks or unknown:
            parser.error(f"Unknown tasks {sorted(unknown)}. Choose from {', '.join(TASK_ASSETS)}.")
    if args.seed < 0 or not math.isfinite(args.gate_factor) or not math.isfinite(args.cfg_alpha):
        parser.error("Use a nonnegative seed and finite gate factor and CFG alpha")
    if args.knn_bank_patches < 2:
        parser.error("--knn-bank-patches must be at least two")
    return args


def _write(path, contents):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _json(path, data):
    _write(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _preflight(context, name, module):
    assets = {}
    for key, *aliases in TASK_ASSETS[name]:
        try:
            assets[key] = {"status": "ready", "path": str(context.bench.path(key, *aliases))}
        except Unavailable as error:
            assets[key] = {"status": "skipped", "reason": str(error)}
    out = {"assets": assets}
    if name in AUDITED:
        try:
            *_, overlap = module.audit(context)
        except Unavailable as error:
            out["zero_overlap"] = {"status": "skipped", "reason": str(error)}
        else:
            out["zero_overlap"] = overlap
    return out


def _status(name, metrics, dry_run):
    if dry_run:
        values = metrics["assets"].values()
        if name == "open_core" and any(value["status"] == "skipped" for value in values):
            return "skipped"
        if metrics.get("zero_overlap", {}).get("status") == "skipped":
            return "partial" if name == "paco_parts" and metrics["assets"]["partimagenet"]["status"] == "ready" else "skipped"
    elif name in {"fg_cls", "dense_knn", "paco_parts"}:
        values = metrics.values()
    else:
        return "ok"
    statuses = [value.get("status") == "skipped" for value in values]
    return "skipped" if all(statuses) else "partial" if any(statuses) else "ok"


def _markdown(summary):
    lines = ["# Vision evaluation", "",
             f"Mode **{summary['mode']}**, checkpoint `{summary['checkpoint']}`.",
             "", "| Task | Status | Metrics or reason |", "| --- | --- | --- |"]

    def compact(metrics):
        values = []
        for key, value in metrics.items():
            if key == "zero_overlap" and isinstance(value, dict) and "remaining_train_overlap" in value:
                values.append(f"train overlap {value['remaining_train_overlap']}")
            elif isinstance(value, float):
                values.append(f"{key} {value:.4f}")
        return ", ".join(values)

    for name, result in summary["tasks"].items():
        metrics = result.get("metrics", {})
        pieces = [compact(metrics)] if compact(metrics) else []
        group = metrics.get("assets", metrics)
        for key, value in group.items():
            if not isinstance(value, dict) or key == "zero_overlap" or key.startswith("by_"):
                continue
            detail = compact(value) or value.get("reason", value.get("status", ""))
            if detail:
                pieces.append(f"{key} {detail}")
        details = result.get("reason") or " / ".join(pieces)
        details = details.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| [{name}]({name}.json) | {result['status']} | {details} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)
    args.bench = Benchmarks(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": args.checkpoint, "mode": args.mode, "device": args.device,
               "seed": args.seed, "batch_size": args.batch_size, "max_samples": args.max_samples,
               "gate_factor": args.gate_factor, "cfg_alpha": args.cfg_alpha,
               "presence_fallback": args.presence_fallback, "dry_run": args.dry_run,
               "probe_epochs": args.probe_epochs, "knn_config": args.knn_config,
               "knn_train_images": args.knn_train_images, "knn_val_images": args.knn_val_images,
               "knn_bank_patches": args.knn_bank_patches, "knn_k": args.knn_k,
               "mvtec_pixel_size": args.mvtec_pixel_size, "davis_window": args.davis_window,
               "davis_radius": args.davis_radius, "davis_topk": args.davis_topk,
               "manifest": str(args.bench.manifest_path) if args.bench.manifest else None,
               "tasks": {}}
    if not args.dry_run:
        model_class = None
        if args.model_class:
            module, _, class_name = args.model_class.partition(":")
            model_class = getattr(importlib.import_module(module), class_name)
        args.model = VisionModel.load(args.checkpoint, args.device, model_class=model_class, mode=args.mode,
                                      gate_factor=args.gate_factor, cfg_alpha=args.cfg_alpha,
                                      presence_fallback=args.presence_fallback)
    for name in args.tasks:
        started = time.monotonic()
        try:
            module = importlib.import_module(f"eval_vision.tasks.{name}")
            metrics = _preflight(args, name, module) if args.dry_run else module.evaluate(args)
            result = {"status": _status(name, metrics, args.dry_run), "metrics": metrics}
        except Unavailable as error:
            result = {"status": "skipped", "reason": str(error)}
        except Exception as error:
            traceback.print_exc()
            result = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
        result.update({"task": name, "seconds": time.monotonic() - started})
        summary["tasks"][name] = result
        _json(args.output_dir / f"{name}.json", result)
        print(f"{name} {result['status']} ({result['seconds']:.1f} s)", flush=True)
    _json(args.output_dir / "summary.json", summary)
    _write(args.output_dir / "summary.md", _markdown(summary))
    return int(any(result["status"] == "error" for result in summary["tasks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
