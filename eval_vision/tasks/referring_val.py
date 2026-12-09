"""Image-disjoint SteerViT referring validation with upstream spatial preprocessing."""

from collections import defaultdict

import numpy as np

from ..data import Unavailable, batches, open_image, parquet_files, parquet_rows, read_json, require, stratified
from ..metrics import intersection_union, mean, optimal_iou, pixel_metrics
from ..segmentation import patch_presence

SOURCES = {"refcoco", "refcoco+", "refcocog", "lvis", "visual genome"}


def audit(context):
    root = context.bench.path("referring_val")
    files = parquet_files(root, "validation")
    metadata = [(i, row) for i, row in parquet_rows(files, ["image_id", "dataset"])
                if row["dataset"].strip().lower() in SOURCES]
    rows, exclusion = context.bench.exclude_training(
        metadata, lambda item: ("coco" if item[1]["image_id"].startswith("COCO_") else "vg",
                                item[1]["image_id"]),
    )
    reviewed = context.bench.evaluation_path("referring_val", root / "zero_leakage_indices.json")
    if reviewed.is_file():
        indices = read_json(reviewed)["row_indices"]
        if set(indices) != {i for i, _ in rows}:
            raise ValueError("The referring validation index and runtime image audit disagree")
    return root, files, rows, exclusion


def _metrics(values):
    return {
        "n_samples": len(values),
        "pmass": mean(v[0] for v in values), "IoU_optimal": mean(v[1] for v in values),
        "IoU_sigmoid_0.5": mean(v[2] for v in values),
        "ROC_P": pixel_metrics(np.concatenate([v[3] for v in values]),
                               np.concatenate([v[4] for v in values]))["ROC_P"],
    }


def evaluate(context):
    from steervit.train_data import get_coco_path, get_visual_genome_path
    from steervit.train_utils import JointImageMaskAugment

    root, files, rows, exclusion = audit(context)
    selected = stratified(rows, context.max_samples, lambda item: item[1]["dataset"], context.seed)
    model = context.model
    joint = JointImageMaskAugment(split="validation", img_res=model.image_size[0])
    coco = str(require(root / "coco"))
    vg = str(require(root / "visual_genome"))

    def examples():
        columns = ["image_id", "dataset", "referential_expression", "mask"]
        for _, row in parquet_rows(files, columns, [index for index, _ in selected]):
            name = row["image_id"]
            path = get_coco_path(coco, name) if name.startswith("COCO_") else get_visual_genome_path(vg, name)
            prompt = row["referential_expression"]
            image, mask = joint(open_image(path), open_image(row["mask"], "1"), prompt)
            yield image, prompt, patch_presence(mask, model), row["dataset"].strip().lower()

    scores = defaultdict(list)
    for batch in batches(examples(), context.batch_size):
        images, prompts, masks, sources = zip(*batch, strict=True)
        prediction = model.predict_heatmaps(model.tensor(images), prompts)
        for soft, sigmoid, mask, source in zip(prediction.softmax.cpu().numpy(),
                                               prediction.sigmoid.cpu().numpy(), masks, sources, strict=True):
            intersection, union = intersection_union(sigmoid >= 0.5, mask)
            scores[source].append((float(soft[mask].sum()), optimal_iou(sigmoid, mask),
                                   intersection / union if union else 1.0, sigmoid, mask))
    if not scores:
        raise Unavailable("No image-disjoint referring validation rows")
    return {**_metrics([item for group in scores.values() for item in group]),
            "by_source": {source: _metrics(values) for source, values in sorted(scores.items())},
            "zero_overlap": exclusion}
