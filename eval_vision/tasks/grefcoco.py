"""gRefCOCO refusal and multi-target segmentation on image-disjoint evaluation splits."""

from collections import defaultdict

import numpy as np

from ..data import Unavailable, batches, open_image, read_json, require, stratified
from ..metrics import intersection_union, mean, pixel_metrics, refusal
from ..segmentation import coco_mask, resize_mask, upsample


def audit(context):
    root = context.bench.path("grefcoco", "gref_coco")
    raw = root / "grefs(unc).json"
    reviewed = context.bench.evaluation_path("grefcoco", root / "grefs_zero_leakage.json")
    source = raw if raw.is_file() else require(reviewed)
    rows = [row for row in read_json(source) if row["split"].lower() in {"val", "testa", "testb", "test"}]
    rows, exclusion = context.bench.exclude_training(rows, lambda row: ("coco", row["image_id"]))
    if source != reviewed and reviewed.is_file():
        filtered = read_json(reviewed)
        if {row["ref_id"]: row for row in filtered} != {row["ref_id"]: row for row in rows}:
            raise ValueError("The filtered gRefCOCO references and runtime image audit disagree")
        rows = filtered
    return root, rows, exclusion


def _segmentation(records):
    if not records:
        return {"gIoU": None, "cIoU": None, "F1max": None, "n_samples": 0}
    intersection, union = sum(x[0] for x in records), sum(x[1] for x in records)
    return {"gIoU": mean(x[0] / x[1] if x[1] else 1.0 for x in records),
            "cIoU": intersection / union if union else None,
            "F1max": pixel_metrics(np.concatenate([x[2] for x in records]),
                                   np.concatenate([x[3] for x in records]))["F1max"],
            "n_samples": len(records)}


def _result(records):
    scores = [r[2] for r in records]
    labels = [r[0] for r in records]
    multi = _segmentation([r[3] for r in records if r[1]])
    return {**refusal(scores, labels), "N-acc": mean(not r[4] for r in records if not r[0]),
            **multi, "n_refusal_samples": len(records), "n_absent": labels.count(False),
            "all_target_counts": _segmentation([r[3] for r in records])}


def evaluate(context):
    root, rows, exclusion = audit(context)
    if not rows:
        raise Unavailable("No image-disjoint gRefCOCO evaluation references")
    anns = {row["id"]: row for row in read_json(require(root / "instances.json"))["annotations"]}
    examples = [(row, sentence.get("sent") or sentence["raw"])
                for row in rows for sentence in row["sentences"]]
    examples = stratified(examples, context.max_samples,
                          lambda e: (e[0]["split"], bool(e[0]["no_target"]), len(e[0]["ann_id"]) > 1),
                          context.seed)
    model = context.model
    all_records, splits = [], defaultdict(list)
    for batch in batches(examples, context.batch_size):
        images, targets, prompts, metadata = [], [], [], []
        for row, sentence in batch:
            image = open_image(root / "train2014" / row["file_name"])
            size = (image.height, image.width)
            target = np.zeros(size, dtype=bool)
            if not row["no_target"]:
                for ann_id in row["ann_id"]:
                    ann = anns[ann_id]
                    if ann["image_id"] != row["image_id"]:
                        raise ValueError(f"gRefCOCO annotation {ann_id} is for a different image")
                    target |= coco_mask(ann["segmentation"], size)
            images.append(image)
            targets.append(target)
            prompts.append(sentence)
            metadata.append(row)
        prediction = model.predict_heatmaps(model.tensor(images, spatial=True), prompts)
        detected = model.is_present(prediction.presence)
        for row, prob, score, found, mask in zip(metadata, prediction.sigmoid.cpu(),
                                                 prediction.presence.tolist(), detected.tolist(), targets,
                                                 strict=True):
            # Score the class union on a bounded pixel grid. Refusal gates the
            # operating-point mask, while F1max sweeps continuous heatmaps.
            mask = resize_mask(mask, model.image_size)
            mask_scores = upsample(prob, model.grid(), model.image_size)[0].numpy()
            intersection, union = intersection_union((mask_scores >= 0.5) & found, mask)
            record = (not bool(row["no_target"]), not row["no_target"] and len(row["ann_id"]) > 1,
                      score, (intersection, union, mask_scores.ravel(), mask.ravel()), found)
            all_records.append(record)
            splits[row["split"]].append(record)
    return {**_result(all_records), "by_split": {key: _result(values) for key, values in sorted(splits.items())},
            "zero_overlap": exclusion, "pixel_grid": model.image_size}
