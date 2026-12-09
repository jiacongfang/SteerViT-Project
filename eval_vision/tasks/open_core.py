"""Absent-target refusal on paired CORE prompts."""

import json
from collections import defaultdict

import torch

from .core import files_and_metadata
from ..data import Unavailable, batches, open_image, parquet_rows, require, stratified
from ..metrics import refusal


def evaluate(context):
    path = context.bench.path("open_core_pairs.jsonl", "open_core")
    if path.is_dir():
        path = require(path / "open_core_pairs.jsonl")
    files, metadata = files_and_metadata(context.bench)
    paired = defaultdict(list)
    with path.open() as stream:
        for row in map(json.loads, stream):
            index = row["row_index"]
            expected = metadata[index]
            if (str(row["image_id"]), row["scene"]) != (expected["image_id"], expected["scene"]):
                raise ValueError(f"Open-CORE row {index} does not match the local CORE snapshot")
            if bool(row["target_present"]) != (row["object"] == expected["object"]):
                raise ValueError(f"Inconsistent Open-CORE target label at row {index}")
            paired[index].append(row)
    if not paired:
        raise Unavailable("Open-CORE pair manifest is empty")
    if any(sum(r["target_present"] for r in group) != 1 or len(group) < 2 for group in paired.values()):
        raise ValueError("Open-CORE requires one present and at least one absent prompt per image")
    indices = stratified(sorted(paired), context.max_samples, lambda i: metadata[i]["scene"], context.seed)
    model = context.model
    scores, labels = [], []
    by_scene = defaultdict(lambda: ([], []))

    def examples():
        for i, row in parquet_rows(files, ["image"], indices):
            image = model.tensor(open_image(row["image"]), spatial=True)[0]
            for pair in paired[i]:
                yield image, pair

    for batch in batches(examples(), context.batch_size):
        images, pairs = zip(*batch, strict=True)
        result = model.predict_heatmaps(torch.stack(images), [pair["prompt"] for pair in pairs])
        for pair, score in zip(pairs, result.presence.tolist(), strict=True):
            label = pair["target_present"]
            scores.append(score)
            labels.append(label)
            scene_scores, scene_labels = by_scene[pair["scene"]]
            scene_scores.append(score)
            scene_labels.append(label)
    return {**refusal(scores, labels), "n_images": len(indices), "n_pairs": len(labels),
            "n_present": sum(labels), "source": "SUN397 (CORE inpainted variants)",
            "by_scene": {scene: refusal(*values) for scene, values in sorted(by_scene.items())}}
