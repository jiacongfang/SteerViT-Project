"""Zero-shot semantic keypoint transfer on the large SPair-71k test split."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from ..data import Unavailable, open_image, read_json, require, stratified

NAMES = {"pottedplant": "potted plant", "tvmonitor": "TV monitor", "aeroplane": "airplane"}


def _transfer(source, target, source_points, source_size, target_size, grid):
    height, width = grid
    coords = torch.as_tensor(source_points, device=source.device, dtype=source.dtype)
    xy = coords / coords.new_tensor(source_size[:2]) * 2 - 1
    sampled = F.grid_sample(source.T.reshape(1, -1, height, width), xy[None, None],
                            mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
    best = (F.normalize(sampled, dim=-1) @ target.T).argmax(dim=-1)
    patch_xy = torch.stack([best % width, best // width], dim=-1)
    return ((patch_xy + 0.5) * coords.new_tensor([target_size[0] / width, target_size[1] / height])).cpu().numpy()


def _report(outcomes):
    return {
        "PCK@0.10_per_image": float(np.mean([value.mean() for value in outcomes])),
        "PCK@0.10_per_point": float(np.concatenate(outcomes).mean()),
        "n_pairs": len(outcomes),
        "n_points": sum(map(len, outcomes)),
    }


def evaluate(context):
    root = context.bench.path("spair71k")
    layout = require(root / "Layout/large/test.txt")
    names = layout.read_text().split()
    selected = stratified(names, context.max_samples, lambda name: name.rsplit(":", 1)[-1], context.seed)
    if not selected:
        raise Unavailable("SPair-71k test layout is empty")
    model = context.model
    part_prompts = read_json(context.spair_part_prompts) if context.spair_part_prompts else {}

    @lru_cache(maxsize=128)
    def feature(category, image, prompt):
        tensor = model.tensor(open_image(root / "JPEGImages" / category / image), spatial=True)
        return F.normalize(model.encode_dense(tensor, prompt)[0], dim=-1)

    by_mode = defaultdict(lambda: defaultdict(list))
    for name in selected:
        row = read_json(root / "PairAnnotation/test" / f"{name}.json")
        category = row["category"]
        class_name = NAMES.get(category, category)
        modes = {"unsteered": None}
        if model.mode != "unsteered":
            modes[model.mode] = f"the {class_name}"
        target = np.asarray(row["trg_kps"])
        src = np.asarray(row["src_kps"])
        if not len(src):
            continue
        box = row["trg_bndbox"]
        tolerance = 0.1 * max(box[2] - box[0], box[3] - box[1])

        def predict(points, prompt):
            return _transfer(feature(category, row["src_imname"], prompt),
                             feature(category, row["trg_imname"], prompt),
                             points, row["src_imsize"], row["trg_imsize"], model.grid())

        for mode, prompt in modes.items():
            prediction = predict(src, prompt)
            by_mode[mode][category].append(np.linalg.norm(prediction - target, axis=-1) <= tolerance)

        parts = part_prompts.get(category, {})
        if parts and model.mode != "unsteered":
            grouping = defaultdict(list)
            for index, keypoint in enumerate(row["kps_ids"]):
                if part := parts.get(str(keypoint)):
                    grouping[part].append(index)
            part_correct = []
            for part, ids in grouping.items():
                predicted = predict(src[ids], f"the {part} of the {class_name}")
                part_correct.append(np.linalg.norm(predicted - target[ids], axis=-1) <= tolerance)
            if part_correct:
                by_mode["part_prompt"][category].append(np.concatenate(part_correct))
    if not by_mode:
        raise Unavailable("Selected SPair-71k pairs contain no keypoints")
    return {mode: {**_report([values for group in categories.values() for values in group]),
                   "by_category": {name: _report(values) for name, values in sorted(categories.items())}}
            for mode, categories in by_mode.items()}
