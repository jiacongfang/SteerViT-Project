"""PASCAL VOC 2012 multi-instance patch attention evaluation."""

from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from ..data import batches, open_image, require
from ..metrics import mean, retrieval_pr_auc
from ..segmentation import padded_tile, patch_presence

CLASSES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "dining table", "dog", "horse", "motorbike", "person", "potted plant",
    "sheep", "sofa", "train", "TV monitor",
)


def evaluate(context):
    root = context.bench.path("voc2012", "mosaic")
    standard = root / "VOCdevkit/VOC2012"
    root = standard if standard.is_dir() else root
    split = require(root / "ImageSets/Segmentation/val.txt")
    names = sorted(split.read_text().split())
    if len(names) != 1449:
        raise ValueError(f"Expected 1449 VOC 2012 segmentation validation images, found {len(names)}")
    rng = np.random.default_rng(42)
    # 362 complete groups plus a final group filled using the first three of
    # the same seeded permutation. The evaluation keeps every validation image.
    shuffled = rng.permutation(names).tolist()
    groups = list(batches((shuffled + shuffled[:3]), 4))
    groups = groups[:context.max_samples]
    model = context.model
    side = model.image_size[0] // 2

    def examples():
        for group in groups:
            image = Image.new("RGB", (side * 2, side * 2))
            labels = Image.new("L", image.size, 255)
            for i, name in enumerate(group):
                rgb = open_image(root / "JPEGImages" / f"{name}.jpg")
                mask = Image.fromarray(np.asarray(open_image(root / "SegmentationClass" / f"{name}.png", None)))
                rgb, mask = padded_tile(rgb, mask, side)
                xy = (side * (i % 2), side * (i // 2))
                image.paste(rgb, xy)
                labels.paste(mask, xy)
            array = np.asarray(labels)
            tensor = model.tensor(image, spatial=True)[0]
            valid = patch_presence(array != 255, model)
            for label in np.unique(array):
                if 0 < label < len(CLASSES):
                    yield tensor, CLASSES[label], patch_presence(array == label, model), valid

    per_class = defaultdict(list)
    for group in batches(examples(), context.batch_size):
        images, names, masks, valid = zip(*group, strict=True)
        maps = model.predict_cls_attention(torch.stack(images), [f"the {name}" for name in names],
                                           interpolate=False)
        for scores, name, mask, valid_patches in zip(maps.cpu().flatten(1).numpy(), names, masks, valid, strict=True):
            per_class[name].append(retrieval_pr_auc(scores[valid_patches], mask[valid_patches]))
    return {"PR-AUC": mean(value for values in per_class.values() for value in values),
            "n_mosaics": len(groups), "n_queries": sum(map(len, per_class.values())),
            "by_class": {name: mean(values) for name, values in sorted(per_class.items())},
            "seed": 42, "last_mosaic_policy": "Fill with three earlier images from the seeded permutation"}
