#!/usr/bin/env python3
"""Evaluate SteerViT's CORE retrieval and training validation benchmarks."""

import argparse
import json
import sys
import tempfile
import time
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SteerViT"))

import core_eval
from steervit import SteerViT
from steervit.train_data import ReferentialSegmentationDataset
from train import SoftCrossEntropyLoss, segmentation_loss

CORE_DATASET = "JonaRuthardt/CORE"
CORE_K = (1, 5)
CORE_REFERENCE_SCENE = "residential_neighborhood"
REPRO = ROOT / "outputs/repro_dinov2_base_16gpu_bf16"
OFFICIAL = ROOT / "checkpoints/steervit_dinov2_base.pth"
CHECKPOINTS = {
    "unsteered": OFFICIAL,
    "official": OFFICIAL,
    "repro_40000": REPRO / f"{REPRO.name}_None_40000.pth",
    "repro_80000": REPRO / f"{REPRO.name}_None_80000.pth",
    "repro_125000_best": REPRO / f"{REPRO.name}_None_best.pth",
}
OUT = ROOT / "outputs/eval"
VAL_MODELS = ("official", "repro_125000_best")
VAL_WORLD_SIZE = 16
VAL_SIZE = 15_925


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="benchmark", required=True)
    for benchmark, variants in (("core", CHECKPOINTS), ("validation", VAL_MODELS)):
        evaluation = subcommands.add_parser(benchmark)
        evaluation.add_argument("model", choices=variants)
        evaluation.add_argument("--num-workers", type=int, default=8)
        evaluation.add_argument("--device", default="cuda")
        evaluation.add_argument("--gpu-memory-limit-gib", type=float)
        evaluation.add_argument("--output", type=Path)
        if benchmark == "core":
            evaluation.add_argument("--batch-size", type=int, default=64)
            evaluation.add_argument("--scene", help="Limit the run to one CORE scene")
            evaluation.add_argument("--verify-reference", action="store_true",
                                    help=f"Check official CORE scores on {CORE_REFERENCE_SCENE}")
    subcommands.add_parser("summarize", help="Combine completed full-run JSONs")
    return parser.parse_args()


@torch.inference_mode()
def encode_core(batches, model, prompt, device):
    features = []
    for images in batches:
        images = images.to(device, non_blocking=True)
        texts = None if prompt is None else [prompt] * images.size(0)
        x = model.get_global_features(images=images, texts=texts)
        x = F.normalize(x.float(), dim=-1)
        if torch.isnan(x).any():
            raise RuntimeError(f"NaN features for prompt {prompt!r}")
        features.append(x)
    return torch.cat(features, dim=0)


def core_query_scores(features, object_indices, image_ids, image_id_to_indices):
    scores = {k: [] for k in CORE_K}
    positives = set(object_indices)
    for i in object_indices:
        similarities = features[i] @ features.T
        variants = image_id_to_indices[image_ids[i]]
        for j in variants:
            similarities[j] = -float("inf")
        valid_positives = positives - set(variants)
        if not valid_positives:
            continue
        for k in CORE_K:
            # Match independent topk calls in core_eval.py, including tie handling.
            top_k = torch.topk(similarities, k=k).indices.tolist()
            scores[k].append(sum(j in valid_positives for j in top_k) / k)
    return scores


def average_core_scores(scores):
    return {
        **{f"precision@{k}": sum(scores[k]) / len(scores[k]) for k in CORE_K},
        "n_queries": len(scores[CORE_K[0]]),
    }


def run_core(model, args):
    dataset = load_dataset(CORE_DATASET, split="test")
    scenes = sorted(set(dataset["scene"]))
    if args.scene:
        if args.scene not in scenes:
            raise ValueError(f"Unknown CORE scene {args.scene!r}. Choose from {scenes}")
        scenes = [args.scene]
    if args.verify_reference and (
        args.model != "official" or CORE_REFERENCE_SCENE not in scenes
    ):
        raise ValueError("Reference verification requires the official checkpoint and reference scene")

    per_scene = {}
    scene_summary = {}
    all_scores = {k: [] for k in CORE_K}
    transform = model.get_transforms()
    for scene in scenes:
        scene_indices = [i for i, name in enumerate(dataset["scene"]) if name == scene]
        scene_dataset = dataset.select(scene_indices)
        image_ids = scene_dataset["image_id"]
        object_to_indices = defaultdict(list)
        image_id_to_indices = defaultdict(list)
        object_to_prompt = {}
        for i, (obj, image_id, prompt) in enumerate(zip(
            scene_dataset["object"], image_ids, scene_dataset["prompt"], strict=True
        )):
            object_to_indices[obj].append(i)
            image_id_to_indices[image_id].append(i)
            if object_to_prompt.setdefault(obj, prompt) != prompt:
                raise ValueError(f"Conflicting prompts for {scene}/{obj}")

        loader = DataLoader(scene_dataset, batch_size=args.batch_size,
                            num_workers=args.num_workers, shuffle=False,
                            collate_fn=core_eval.ImageCollator(transform))
        # Copy out of DataLoader shared memory and reuse the exact transformed batches.
        batches = [batch.clone() for batch in tqdm(loader, desc=f"Images {scene}", mininterval=10)]
        unsteered = args.model == "unsteered"
        if unsteered:
            features = encode_core(batches, model, None, args.device)
        per_scene[scene] = {}
        scene_scores = {k: [] for k in CORE_K}
        for obj in sorted(object_to_indices):
            prompt = object_to_prompt[obj]
            if not unsteered:
                features = encode_core(batches, model, prompt, args.device)
            query_args = (object_to_indices[obj], image_ids, image_id_to_indices)
            scores = core_query_scores(features, *query_args)
            if args.verify_reference and scene == CORE_REFERENCE_SCENE:
                reference_features = core_eval.encode_dataset(
                    scene_dataset, model, transform, prompt, args.batch_size, args.num_workers,
                    args.device,
                )
                if not torch.equal(reference_features, features):
                    raise AssertionError(f"CORE reference features differ for {scene}/{obj}")
                for k in CORE_K:
                    expected = core_eval.precision_at_k_for_object(reference_features, *query_args, k)
                    if scores[k] != expected:
                        raise AssertionError(f"CORE reference P@{k} scores differ for {scene}/{obj}")
            if scores[CORE_K[0]]:
                per_scene[scene][obj] = {**average_core_scores(scores), "prompt": prompt}
                for k in CORE_K:
                    scene_scores[k].extend(scores[k])

        scene_summary[scene] = average_core_scores(scene_scores)
        print(f"{scene}: {scene_summary[scene]}", flush=True)
        for k in CORE_K:
            all_scores[k].extend(scene_scores[k])
        del batches

    result = {
        "dataset": CORE_DATASET,
        "split": "test",
        "dataset_fingerprint": dataset._fingerprint,
        "precision": "fp32",
        "batch_size": args.batch_size,
        "texts": None if args.model == "unsteered" else "CORE object prompt",
        "global": average_core_scores(all_scores),
        "scene_summary": scene_summary,
        "per_scene": per_scene,
    }
    if args.verify_reference:
        result["reference_verification"] = {
            "reference": "SteerViT/core_eval.py",
            "scene": CORE_REFERENCE_SCENE,
            "n_queries": scene_summary[CORE_REFERENCE_SCENE]["n_queries"],
            "exact_feature_match": True,
            "per_query_precision_max_abs_diff": {f"precision@{k}": 0.0 for k in CORE_K},
        }
    return result


def training_val_batches(size, batch_size):
    rank_batches = []
    for rank in range(VAL_WORLD_SIZE):
        indices = range(rank, size, VAL_WORLD_SIZE)
        rank_batches.append([indices[i:i + batch_size] for i in range(0, len(indices), batch_size)])
    return rank_batches


@torch.inference_mode()
def run_validation(model, args):
    # Match the saved run's dataset, per-rank batch shapes, and aggregation order.
    config = OmegaConf.load(REPRO / "config_snapshot.yaml")
    data_config = OmegaConf.load(REPRO / "data_config_snapshot.yaml")
    batch_size = config.train.batch_size
    allowed = list(config.data.allowed_datasets)
    dataset = ReferentialSegmentationDataset(
        data_config, "validation", transforms=model.get_transforms(),
        img_res=model.image_size[0], patch_size=model.patch_size, allowed_datasets=allowed,
    )
    if len(dataset) != VAL_SIZE:
        raise ValueError(f"Expected {VAL_SIZE} validation examples, found {len(dataset)}")

    rank_batches = training_val_batches(len(dataset), batch_size)
    loader = DataLoader(dataset, batch_sampler=list(chain.from_iterable(rank_batches)),
                        num_workers=args.num_workers, pin_memory=True)
    criterion = SoftCrossEntropyLoss()
    bf16 = config.train.precision == "bf16"
    sums = defaultdict(float)
    counts = Counter()
    with tqdm(loader, desc="Training validation", mininterval=10) as progress:
        samples = iter(progress)
        for batches in rank_batches:
            rank_sums = defaultdict(float)
            rank_counts = Counter()
            for _ in batches:
                sample = next(samples)
                images = sample["image"].to(args.device, non_blocking=True)
                targets = sample["target_patch_wise"].to(args.device, non_blocking=True)
                logits, loss = segmentation_loss(
                    model, criterion, images, sample["prompt"], targets, bf16, reduction=None,
                )
                pmass = (F.softmax(logits, dim=-1) * (targets.flatten(1) > 0).float()).sum(dim=-1)
                for name, sample_loss, mass in zip(sample["dataset"], loss.tolist(), pmass.tolist()):
                    for group in ("AVG", name):
                        rank_sums[f"loss/val/{group}"] += sample_loss
                        rank_sums[f"pmass/val/{group}"] += mass
                        rank_counts[group] += 1
            for key, value in rank_sums.items():
                sums[key] += value
            counts.update(rank_counts)
        if next(samples, None) is not None:
            raise RuntimeError("Validation loader returned extra batches")
    if counts["AVG"] != VAL_SIZE:
        raise RuntimeError(f"Evaluated {counts['AVG']} of {VAL_SIZE} validation examples")

    return {
        "dataset": data_config.dataset,
        "split": "validation",
        "dataset_fingerprint": dataset.dataset._fingerprint,
        "allowed_datasets": allowed,
        "counts": dict(sorted(counts.items())),
        "batch_size": batch_size,
        "training_sampler_world_size": VAL_WORLD_SIZE,
        "forward_precision": config.train.precision,
        "metric_precision": "fp32",
        "metrics": {key: value / counts[key.split('/', 2)[2]] for key, value in sorted(sums.items())},
    }


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def summarize():
    core = {name: json.loads((OUT / f"core_{name}.json").read_text()) for name in CHECKPOINTS}
    validation = {
        name: json.loads((OUT / f"validation_{name}.json").read_text()) for name in VAL_MODELS
    }
    official_core = core["official"]
    if not official_core["reference_verification"]["exact_feature_match"]:
        raise ValueError("Official CORE reference comparison did not pass")
    for result in core.values():
        for key in ("dataset_fingerprint", "batch_size"):
            if result[key] != official_core[key]:
                raise ValueError(f"Inconsistent CORE {key} for {result['model']}")
        if result["scene_summary"].keys() != official_core["scene_summary"].keys():
            raise ValueError(f"Inconsistent CORE scene coverage for {result['model']}")
        if result["global"]["n_queries"] != official_core["global"]["n_queries"]:
            raise ValueError(f"Inconsistent CORE query count for {result['model']}")
    official_validation = validation["official"]
    best_validation = validation["repro_125000_best"]
    for key in ("dataset_fingerprint", "allowed_datasets", "counts", "batch_size",
                "training_sampler_world_size", "forward_precision", "metric_precision"):
        if best_validation[key] != official_validation[key]:
            raise ValueError(f"Inconsistent validation {key}")
    with (REPRO / f"{REPRO.name}_metrics.jsonl").open() as log:
        logged_step = [entry for entry in map(json.loads, log)
                       if entry["step"] == 125_000 and "pmass/val/AVG" in entry]
    if len(logged_step) != 1:
        raise ValueError(f"Expected one step-125,000 training validation entry, found {len(logged_step)}")
    training_metrics = {key: value for key, value in logged_step[0].items() if "/val/" in key}
    reevaluated = best_validation["metrics"]
    write_json(OUT / "repro_comparison_summary.json", {
        "core": core,
        "validation": validation,
        "repro_125000_training_log": training_metrics,
        "repro_125000_reevaluation_minus_training_log": {
            key: reevaluated[key] - value for key, value in training_metrics.items()
        },
    })


def main():
    args = parse_args()
    if args.benchmark == "summarize":
        summarize()
        return
    if args.num_workers < 0 or getattr(args, "batch_size", 1) < 1:
        raise ValueError("Use a positive batch size and nonnegative number of workers")

    device = torch.device(args.device)
    if args.gpu_memory_limit_gib is not None:
        if device.type != "cuda" or args.gpu_memory_limit_gib <= 0:
            raise ValueError("The GPU memory limit requires CUDA and a positive value")
        device_index = torch.cuda.current_device() if device.index is None else device.index
        total = torch.cuda.get_device_properties(device_index).total_memory
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_limit_gib * 1024**3 / total, device_index)
    start = time.perf_counter()
    model = SteerViT.from_pretrained(str(CHECKPOINTS[args.model]), device=args.device)
    # The final block saves its attention map for visualization. Release it after
    # each forward to keep subsequent evaluation batches within the VRAM budget.
    model.vision_model.trunk.blocks[-1].attn.register_forward_hook(
        lambda module, _inputs, _output: setattr(module, "attn_map", None)
    )
    evaluate = run_core if args.benchmark == "core" else run_validation
    result = evaluate(model, args)
    result.update({
        "model": args.model,
        "checkpoint": str(CHECKPOINTS[args.model].relative_to(ROOT)),
        "wall_seconds": time.perf_counter() - start,
        "num_workers": args.num_workers,
        "torch_version": torch.__version__,
    })
    if device.type == "cuda":
        result.update({
            "gpu": torch.cuda.get_device_name(device),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        })
    output = args.output
    if output is None:
        scene_suffix = f"_{args.scene}" if getattr(args, "scene", None) else ""
        output = OUT / f"{args.benchmark}_{args.model}{scene_suffix}.json"
    write_json(output, result)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
