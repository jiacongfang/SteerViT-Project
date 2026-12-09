"""DAVIS-2017 semi-supervised VOS with frozen dense temporal kNN."""

from collections import deque
from math import ceil

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from ..data import Unavailable, batches, open_image, read_json, require
from ..metrics import intersection_union, mean
from ..segmentation import resize_mask, upsample

OBJECTS = {
    "bike-packing": "bicycles and people", "blackswan": "black swan", "bmx-trees": "bicycle and rider",
    "breakdance": "dancers", "camel": "camel", "car-roundabout": "car", "car-shadow": "car",
    "cows": "cows", "dance-twirl": "dancers", "dog": "dog", "dogs-jump": "dogs",
    "drift-chicane": "car", "drift-straight": "car", "goat": "goat", "gold-fish": "goldfish",
    "horsejump-high": "horse and rider", "india": "people", "judo": "judo athletes",
    "kite-surf": "kite and surfer", "lab-coat": "person in a lab coat", "libby": "dog",
    "loading": "people loading objects", "mbike-trick": "motorcycle and rider",
    "motocross-jump": "motorcycle and rider", "paragliding-launch": "paraglider and pilot",
    "parkour": "person", "pigs": "pigs", "scooter-black": "scooter and rider",
    "shooting": "shooter and target", "soapbox": "soapbox car and rider",
}


def _boundary(mask):
    east = np.zeros_like(mask)
    south = np.zeros_like(mask)
    southeast = np.zeros_like(mask)
    east[:, :-1] = mask[:, 1:]
    south[:-1] = mask[1:]
    southeast[:-1, :-1] = mask[1:, 1:]
    edge = (mask ^ east) | (mask ^ south) | (mask ^ southeast)
    edge[-1] = mask[-1] ^ east[-1]
    edge[:, -1] = mask[:, -1] ^ south[:, -1]
    edge[-1, -1] = False
    return edge


def _boundary_f(prediction, mask, disk):
    predicted_edges, target_edges = _boundary(prediction), _boundary(mask)
    p, t = predicted_edges.sum(), target_edges.sum()
    if not p or not t:
        return float(p == t)
    target_dilation = ndimage.binary_dilation(target_edges, structure=disk)
    prediction_dilation = ndimage.binary_dilation(predicted_edges, structure=disk)
    precision = np.count_nonzero(predicted_edges & target_dilation) / p
    recall = np.count_nonzero(target_edges & prediction_dilation) / t
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _propagate(query, first, recent, locality, topk):
    features, distributions = zip(first, *recent, strict=True)
    scores = query @ torch.cat(features).T
    if recent:
        scores[:, len(query):].masked_fill_(~locality.repeat(1, len(recent)), -torch.inf)
    values, neighbors = scores.topk(min(topk, scores.shape[1]), dim=-1)
    probabilities = (values / 0.07).softmax(dim=-1)
    return (torch.cat(distributions)[neighbors] * probabilities[:, :, None]).sum(dim=1)


def _sequence(context, frames, annotations, prompt):
    model = context.model
    grid = model.grid()
    first_mask = np.asarray(open_image(annotations / f"{frames[0].stem}.png", None))
    labels = np.r_[0, np.unique(first_mask[(first_mask > 0) & (first_mask != 255)])]
    if len(labels) <= 1:
        raise ValueError(f"No initial foreground object in {annotations}")
    threshold = ceil(0.008 * np.linalg.norm(first_mask.shape))
    yy, xx = np.ogrid[-threshold:threshold + 1, -threshold:threshold + 1]
    disk = xx * xx + yy * yy <= threshold * threshold
    y, x = torch.meshgrid(torch.arange(grid[0], device=model.device),
                          torch.arange(grid[1], device=model.device), indexing="ij")
    locations = torch.stack([y.ravel(), x.ravel()], dim=1)
    locality = ((locations[:, None] - locations[None]).abs() <= context.davis_radius).all(dim=-1)
    initial_labels = []
    for label in labels:
        # Area pooling keeps small first-frame instances visible in the bank.
        resized = resize_mask(first_mask == label, model.image_size).copy()
        tensor = torch.as_tensor(resized, device=model.device).float()[None, None]
        initial_labels.append(F.avg_pool2d(tensor, model.patch_size).flatten())
    initial = torch.stack(initial_labels, dim=-1)
    recent = deque(maxlen=context.davis_window)
    sums_j, sums_f = [[] for _ in labels[1:]], [[] for _ in labels[1:]]
    first = None
    for group in batches(frames, context.batch_size):
        images = model.tensor([open_image(path) for path in group], spatial=True)
        features = F.normalize(model.encode_dense(images, prompt), dim=-1)
        for path, feature in zip(group, features, strict=True):
            if first is None:
                first = (feature, initial)
                continue
            soft = _propagate(feature, first, recent, locality, context.davis_topk)
            recent.append((feature, soft))
            mask = np.asarray(open_image(annotations / f"{path.stem}.png", None))
            prediction = labels[upsample(soft.T, grid, mask.shape).argmax(0).cpu().numpy()]
            for index, label in enumerate(labels[1:]):
                expected = mask == label
                detected = (prediction == label) & (mask != 255)
                intersection, union = intersection_union(detected, expected)
                sums_j[index].append(intersection / union if union else 1.0)
                sums_f[index].append(_boundary_f(detected, expected, disk))
    return [mean(values) for values in sums_j], [mean(values) for values in sums_f]


def _result(js, fs):
    j, f = mean(js), mean(fs)
    return {"J": j, "F": f, "J&F": (j + f) / 2 if j is not None and f is not None else None,
            "n_objects": len(js)}


def evaluate(context):
    root = context.bench.path("davis2017", "davis_vos")
    split = require(root / "ImageSets/2017/val.txt").read_text().splitlines()
    custom = read_json(context.davis_prompts) if context.davis_prompts else {}
    model = context.model
    totals = {"unsteered": ([], [], {})}
    if model.mode != "unsteered":
        totals[model.mode] = ([], [], {})
    remaining = context.max_samples
    for seq in split:
        if remaining is not None and remaining < 1:
            break
        images = require(root / "JPEGImages/480p" / seq)
        annotations = require(root / "Annotations/480p" / seq)
        # DAVIS semi-supervised evaluation ignores the given first mask and the
        # last annotated frame.
        frames = sorted(images.glob("*.jpg"))[:-1]
        if remaining is not None:
            frames = frames[:remaining + 1]
            remaining -= len(frames) - 1
        if len(frames) < 2:
            continue
        for mode, (all_j, all_f, sequences) in totals.items():
            prompt = None if mode == "unsteered" else custom.get(seq, f"the {OBJECTS.get(seq, 'objects')}")
            js, fs = _sequence(context, frames, annotations, prompt)
            all_j.extend(js)
            all_f.extend(fs)
            sequences[seq] = {**_result(js, fs), "n_scored_frames": len(frames) - 1, "prompt": prompt}
    if not totals["unsteered"][2]:
        raise Unavailable("No DAVIS validation frames to score")
    return {mode: {**_result(js, fs), "by_sequence": results,
                   "n_scored_frames": sum(row["n_scored_frames"] for row in results.values())}
            for mode, (js, fs, results) in totals.items()}
