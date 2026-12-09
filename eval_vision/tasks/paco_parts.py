"""Image-disjoint zero-shot object-part segmentation."""

import re
from collections import defaultdict

import numpy as np

from ..data import Unavailable, open_image, read_json, require, stratified
from ..metrics import mean
from ..segmentation import binary_segmentation, coco_mask


def audit(context):
    root = context.bench.path("paco", "paco_parts")
    raw = root / "paco_lvis_v1_val.json"
    reviewed = context.bench.evaluation_path("paco", root / "paco_lvis_v1_val_zero_leakage.json")
    source = raw if raw.is_file() else require(reviewed)
    data = read_json(source)
    rows, exclusion = context.bench.exclude_training(data["images"], lambda row: ("coco", row["id"]))
    if source != reviewed and reviewed.is_file():
        filtered = read_json(reviewed)
        if {row["id"]: row for row in filtered["images"]} != {row["id"]: row for row in rows}:
            raise ValueError("The filtered PACO data and runtime image audit disagree")
        data = filtered
    return root, data, rows, exclusion


def natural_name(name):
    return re.sub(r"\s*\([^)]*\)", "", name.replace("_", " ")).strip()


def _partimagenet(context):
    root = context.bench.path("partimagenet", "part_imagenet")
    standard = context.bench.evaluation_path("partimagenet", root / "annotations/test/test.json")
    for candidate in (standard, root / "test.json", root / "annotations/test.json",
                      root / "annotations/partimagenet_test.json"):
        if candidate.is_file():
            data = read_json(candidate)
            break
    else:
        raise Unavailable("PartImageNet requires COCO-format test polygon annotations")
    images = {row["id"]: row for row in data["images"]}
    if any(not re.fullmatch(r"n\d{8}_\d+\.[A-Za-z]+", row["file_name"]) for row in images.values()):
        raise ValueError("PartImageNet test images must have native ImageNet identities")
    names = {row["id"]: row["name"] for row in data["categories"]}
    groups = defaultdict(list)
    for ann in data["annotations"]:
        groups[ann["image_id"], names[ann["category_id"]]].append(ann)
    selected = stratified(list(groups.items()), context.max_samples, lambda x: x[0][1], context.seed)

    by_part = defaultdict(list)
    for example in selected:
        by_part[example[0][1]].append(example)

    def samples(examples):
        for (image_id, category), annotations in examples:
            row = images[image_id]
            parts = category.replace("_", " ").split(maxsplit=1)
            object_name, part = parts if len(parts) == 2 else ("object", parts[0])
            if part.lower() == "tier":
                part = "tire"
            location = next((root / prefix / row["file_name"] for prefix in ("", "test", "images", "images/test")
                             if (root / prefix / row["file_name"]).is_file()), None)
            if location is None:
                raise Unavailable(f"Missing PartImageNet image {row['file_name']}")
            image = open_image(location)
            size = (image.height, image.width)
            mask = np.zeros(size, dtype=bool)
            for ann in annotations:
                mask |= coco_mask(ann["segmentation"], size)
            yield image, f"the {part.lower()} of the {object_name.lower()}", mask

    if not selected:
        raise Unavailable("PartImageNet test has no part annotations")
    results = {part: binary_segmentation(context.model, samples(examples), context.batch_size)
               for part, examples in sorted(by_part.items())}
    return {**{key: mean(row[key] for row in results.values()) for key in ("ROC_P", "F1max", "IoU", "MAE")},
            "by_part": results, "n_images": len({key[0] for key, _ in selected}),
            "n_samples": len(selected), "dataset": "partimagenet", "source": "ImageNet"}


def _paco(context):
    root, data, eligible, exclusion = audit(context)
    images = {row["id"]: row for row in eligible}
    part_names = {row["id"]: row["name"] for row in data["categories"] if row["supercategory"] == "PART"}
    groups = defaultdict(list)
    for ann in data["annotations"]:
        if ann["image_id"] in images and ann["category_id"] in part_names:
            groups[ann["image_id"], ann["category_id"]].append(ann)
    if not groups:
        raise Unavailable("No image-disjoint PACO part annotations")
    selected = stratified(list(groups.items()), context.max_samples, lambda x: x[0][1], context.seed)

    def samples():
        for (image_id, category), annotations in selected:
            row = images[image_id]
            image = open_image(root / "coco2017" / row["file_name"])
            size = (image.height, image.width)
            mask = np.zeros(size, dtype=bool)
            for ann in annotations:
                mask |= coco_mask(ann["segmentation"], size)
            obj, part = part_names[category].split(":", 1)
            yield image, f"the {natural_name(part)} of the {natural_name(obj)}", mask

    return {**binary_segmentation(context.model, samples(), context.batch_size), "dataset": "paco",
            "n_images": len({key[0] for key, _ in selected}), "zero_overlap": exclusion}


def evaluate(context):
    outputs = {}
    for name, evaluate_dataset in (("partimagenet", _partimagenet), ("paco", _paco)):
        try:
            outputs[name] = evaluate_dataset(context)
        except Unavailable as error:
            outputs[name] = {"status": "skipped", "reason": str(error)}
    return outputs
