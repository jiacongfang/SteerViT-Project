"""Zero-shot MVTec anomaly localization and image-level scoring."""

from collections import defaultdict

import numpy as np

from ..data import Unavailable, batches, open_image, read_json, stratified
from ..metrics import mean, per_region_overlap, pixel_metrics, refusal
from ..segmentation import resize_mask, upsample

TEMPLATES = (
    "the anomaly in the {}.", "the defect on the {}.", "the damaged area of the {}.",
    "the abnormal region of the {}.", "the imperfection on the {}.", "the flaw in the {}.",
    "the faulty part of the {}.", "the irregularity on the {}.",
    "the defective area of the {}.", "the anomalous part of the {}.",
)


def _samples(root):
    snapshot = root / "samples_test.json"
    if snapshot.is_file():
        for row in read_json(snapshot)["samples"]:
            if row["split"] != "test":
                raise ValueError("MVTec test manifest contains a non-test image")
            mask = row.get("defect_mask")
            yield (row["category"]["label"], root / row["filepath"],
                   root / mask["mask_path"] if mask else None, row["defect"]["label"] != "good")
        return
    for image in sorted(root.glob("*/test/*/*")):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        category = image.parents[2]
        defect = image.parent.name
        mask = category / "ground_truth" / defect / f"{image.stem}_mask.png"
        yield category.name, image, mask if defect != "good" else None, defect != "good"


def evaluate(context):
    root = context.bench.path("mvtec_ad", "mvtec", "mvtec_image_auroc")
    selected = stratified(list(_samples(root)), context.max_samples, lambda row: (row[0], row[3]), context.seed)
    if not selected:
        raise Unavailable("MVTec test images and annotations are unavailable")
    grouped = defaultdict(list)
    for row in selected:
        grouped[row[0]].append(row)
    model = context.model
    size = (context.mvtec_pixel_size,) * 2
    outputs = {}
    for category, rows in sorted(grouped.items()):
        object_name = category.replace("_", " ")
        scores, masks, present, maxima, labels = [], [], [], [], []
        for group in batches(rows, context.batch_size):
            images = [open_image(row[1]) for row in group]
            tensor = model.tensor(images, spatial=True)
            prompts = [template.format(object_name) for template in TEMPLATES]
            if model.mode == "unsteered":
                prompts = [None]
            probability, presence = 0, 0
            for prompt in prompts:
                output = model.predict_heatmaps(tensor, prompt)
                probability = probability + output.softmax
                presence = presence + output.presence
            maps = upsample(probability / len(prompts), model.grid(), size).cpu().numpy()
            present.extend((presence / len(prompts)).tolist())
            maxima.extend(maps.max(axis=(1, 2)).tolist())
            for heatmap, (_, _, annotation, anomalous) in zip(maps, group, strict=True):
                if anomalous and annotation is None:
                    raise Unavailable(f"Missing MVTec defect mask for {category}")
                mask = (resize_mask(open_image(annotation, "L"), size) > 0
                        if annotation else np.zeros(size, dtype=bool))
                scores.append(heatmap)
                masks.append(mask)
                labels.append(anomalous)
        outputs[category] = {
            **pixel_metrics(np.concatenate(scores).ravel(), np.concatenate(masks).ravel()),
            "PRO": per_region_overlap(scores, masks),
            "image_AUROC_presence": refusal(present, labels)["AUROC"],
            "image_AUROC_max_heatmap": refusal(maxima, labels)["AUROC"],
            "n_images": len(rows), "n_anomalous": sum(labels),
        }
    keys = ("ROC_P", "PRO", "F1max", "image_AUROC_presence", "image_AUROC_max_heatmap")
    return {**{key: mean(values[key] for values in outputs.values()) for key in keys},
            "by_category": outputs, "n_images": len(selected), "pixel_grid": size,
            "prompts": list(TEMPLATES), "pixel_score": "mean prompt softmax", "pro_fpr_cutoff": 0.3}
