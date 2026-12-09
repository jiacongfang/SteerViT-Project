"""GeneCIS Focus Object retrieval with whole-query COCO exclusions."""

from collections import defaultdict

import numpy as np
import torch

from ..data import Unavailable, batches, open_image, read_json, require, stratified


def image_ids(row):
    return [row[role]["val_image_id"] for role in ("reference", "target")] + [
        item["val_image_id"] for item in row["gallery"]
    ]


def audit(context):
    root = context.bench.path("genecis")
    raw = root / "focus_object.json"
    reviewed = context.bench.evaluation_path("genecis", root / "focus_object_zero_leakage.json")
    source = raw if raw.is_file() else require(reviewed)
    rows = read_json(source)
    ids = sorted({identifier for row in rows for identifier in image_ids(row)})
    eligible, exclusion = context.bench.exclude_training(ids, lambda identifier: ("coco", identifier))
    eligible = set(eligible)
    kept = [row for row in rows if all(identifier in eligible for identifier in image_ids(row))]
    if source != reviewed and reviewed.is_file():
        filtered = read_json(reviewed)
        if filtered != kept:
            raise ValueError("The filtered GeneCIS queries and runtime image audit disagree")
        kept = filtered
    remaining = {identifier for row in kept for identifier in image_ids(row)}
    if remaining & context.bench.train_ids["coco"]:
        raise AssertionError("GeneCIS reference, target, or gallery overlaps training")
    return root, kept, {**exclusion, "eligible_unique_images": len(remaining),
                        "checked_queries": len(rows), "excluded_queries": len(rows) - len(kept)}


def evaluate(context):
    root, rows, exclusion = audit(context)
    selected = stratified(rows, context.max_samples, lambda row: row["condition"], context.seed)
    if not selected:
        raise Unavailable("No fully image-disjoint GeneCIS Focus Object queries")
    images = require(root / "coco_val2017")
    model = context.model
    groups = defaultdict(list)
    for row in selected:
        groups[None if model.mode == "unsteered" else f"the {row['condition']}"].append(row)
    ranks = []
    for prompt, queries in groups.items():
        ids = sorted({identifier for row in queries for identifier in image_ids(row)})
        features = {}
        for group in batches(ids, context.batch_size):
            batch = [open_image(images / f"{identifier:012d}.jpg") for identifier in group]
            features.update(zip(group, model.encode_global(batch, prompt), strict=True))
        for row in queries:
            reference, target, *gallery = image_ids(row)
            # The target is stored separately by the official release.
            candidates = list(dict.fromkeys([target, *gallery]))
            similarities = torch.stack([features[key] for key in candidates]) @ features[reference]
            order = similarities.argsort(descending=True, stable=True)
            ranks.append(int((order == 0).nonzero()[0]) + 1)
    return {**{f"R@{k}": float(np.mean(np.asarray(ranks) <= k)) for k in (1, 2, 3)},
            "n_queries": len(ranks), "split": "focus_object", "zero_overlap": exclusion}
