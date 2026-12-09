"""Per-class OpenHummingBird-style binary patch retrieval."""

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ..data import Unavailable, batches, open_image, require
from ..metrics import mean
from ..segmentation import resize_mask

CITY = {
    7: "road", 8: "sidewalk", 11: "building", 12: "wall", 13: "fence", 17: "pole",
    19: "traffic light", 20: "traffic sign", 21: "vegetation", 22: "terrain", 23: "sky",
    24: "person", 25: "rider", 26: "car", 27: "truck", 28: "bus", 31: "train",
    32: "motorcycle", 33: "bicycle",
}


def _ade(root):
    info = require(root / "objectInfo150.txt").read_text().splitlines()[1:]
    names = {int(line.split("\t")[0]): line.split("\t")[-1].split(",")[0].strip() for line in info}

    def split(name):
        return [(image, root / "annotations" / name / f"{image.stem}.png")
                for image in sorted(require(root / "images" / name).glob("*.jpg"))]

    return names, split("training"), split("validation")


def _city(root):
    def split(name):
        images = require(root / "leftImg8bit" / name)
        return [(image, root / "gtFine" / name / image.parent.name /
                 image.name.replace("_leftImg8bit.png", "_gtFine_labelIds.png"))
                for image in sorted(images.glob("*/*_leftImg8bit.png"))]

    return CITY, split("train"), split("val")


def _index(rows, classes):
    membership = defaultdict(list)
    for index, (_, target) in enumerate(rows):
        values = np.unique(np.asarray(open_image(target, None)))
        for value in values:
            if value in classes:
                membership[int(value)].append(index)
    return membership


def _choose(rows, positives, limit, rng):
    if limit is None:
        return rows
    positive_ids = np.asarray(positives)
    negative_mask = np.ones(len(rows), dtype=bool)
    negative_mask[positive_ids] = False
    negative_ids = np.flatnonzero(negative_mask)
    p = min(len(positive_ids), max(1, limit // 2))
    n = min(len(negative_ids), limit - p)
    p = min(len(positive_ids), limit - n)
    ids = np.r_[rng.choice(positive_ids, p, replace=False),
                rng.choice(negative_ids, n, replace=False)].astype(int)
    return [rows[i] for i in ids]


def _encode(context, rows, prompt, class_id, valid_labels):
    model = context.model
    grid = model.grid()
    for group in batches(rows, context.batch_size):
        images, targets = zip(*group, strict=True)
        batch = model.tensor([open_image(image) for image in images], spatial=True)
        features = F.normalize(model.encode_dense(batch, prompt), dim=-1)
        labels = np.stack([resize_mask(open_image(path, None), grid).ravel() for path in targets])
        yield features, torch.as_tensor(labels == class_id, device=model.device), torch.as_tensor(
            np.isin(labels, valid_labels), device=model.device
        )


def _reference(context, rows, prompt, class_id, valid_labels, rng):
    bank = [[], []]
    priorities = [[], []]
    cap = context.knn_bank_patches // 2
    for features, labels, valid in _encode(context, rows, prompt, class_id, valid_labels):
        for label in range(2):
            candidates = features[(labels == bool(label)) & valid]
            if not len(candidates):
                continue
            random = torch.as_tensor(rng.random(len(candidates)), device=features.device)
            if len(bank[label]):
                candidates = torch.cat([bank[label], candidates])
                random = torch.cat([priorities[label], random])
            indices = random.topk(min(cap, len(random)), sorted=False).indices
            bank[label] = candidates[indices]
            priorities[label] = random[indices]
    if any(len(entry) == 0 for entry in bank):
        return None, None
    return torch.cat(bank), torch.arange(sum(map(len, bank)), device=bank[0].device) >= len(bank[0])


def _predict(context, queries, bank, labels):
    pieces = []
    for block in queries.split(1024):
        similarity = block @ bank.T
        values, indices = similarity.topk(min(context.knn_k, len(bank)), dim=-1)
        weights = (values / 0.07).softmax(dim=-1)
        pieces.append((weights * labels[indices]).sum(dim=-1) >= 0.5)
    return torch.cat(pieces)


def _evaluate_dataset(context, root, layout):
    classes, train, val = layout(root)
    if not train or not val:
        raise Unavailable("Dense kNN requires matched training and validation masks")
    # The tiny smoke configuration samples stratified classes as well as image
    # budgets. Normal runs evaluate every declared semantic class.
    class_ids = list(classes)
    if context.max_samples is not None:
        class_ids = class_ids[:max(1, min(len(class_ids), context.max_samples // 4))]
    if context.max_samples is not None:
        rng = np.random.default_rng(context.seed)
        train = [train[i] for i in rng.choice(len(train), min(len(train), 128), replace=False)]
        val = [val[i] for i in rng.choice(len(val), min(len(val), 96), replace=False)]
    train_index, val_index = _index(train, class_ids), _index(val, class_ids)
    result = {}
    for class_id in class_ids:
        if not train_index[class_id] or not val_index[class_id]:
            continue
        prompt = f"the {classes[class_id]}"
        rng = np.random.default_rng(context.seed + class_id)
        train_cap = val_cap = context.max_samples
        if context.max_samples is None and context.knn_config == "stratified":
            train_cap, val_cap = context.knn_train_images, context.knn_val_images
        refs = _choose(train, train_index[class_id], train_cap, rng)
        queries = _choose(val, val_index[class_id], val_cap, rng)
        bank, bank_labels = _reference(context, refs, prompt, class_id, list(classes), rng)
        if bank is None:
            continue
        intersection = torch.zeros(2, dtype=torch.int64, device=context.model.device)
        union = torch.zeros_like(intersection)
        for features, actual, valid in _encode(context, queries, prompt, class_id, list(classes)):
            prediction = _predict(context, features.flatten(0, 1), bank, bank_labels).reshape_as(actual)
            for label in range(2):
                expected = actual == bool(label)
                predicted = prediction == bool(label)
                intersection[label] += (expected & predicted & valid).sum()
                union[label] += ((expected | predicted) & valid).sum()
        ious = [i / u if u else None for i, u in zip(intersection.tolist(), union.tolist(), strict=True)]
        result[classes[class_id]] = {"binary_mIoU": mean(ious), "background_IoU": ious[0],
                                     "foreground_IoU": ious[1], "n_reference_images": len(refs),
                                     "n_validation_images": len(queries), "n_reference_patches": len(bank)}
    if not result:
        raise Unavailable("No usable foreground/background reference pairs")
    return {"binary_mIoU": mean(row["binary_mIoU"] for row in result.values()), "by_class": result,
            "classes_evaluated": len(result), "classes_total": len(classes), "config": context.knn_config}


def evaluate(context):
    out = {}
    for name, layout in (("ade20k", _ade), ("cityscapes", _city)):
        try:
            out[name] = _evaluate_dataset(context, context.bench.path(name), layout)
        except Unavailable as error:
            out[name] = {"status": "skipped", "reason": str(error)}
    return out
