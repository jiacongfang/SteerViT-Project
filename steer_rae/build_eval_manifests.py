"""Build the locked COCO edits, held-out calibration set and localized PIE-Bench++ subset."""

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/steer_rae_eval"
PROBE = ROOT / "outputs/rae_probe/killswitches"
SIDE = 224
SPLITS = ("refcoco", "refcocog")
PIE_DIRS = ("0_random_140", "1_change_object_80", "4_change_attribute_content_40",
            "5_change_attribute_pose_40", "6_change_attribute_color_40", "7_change_attribute_material_40")
CATEGORIES = {"bus", "car", "train", "truck", "boat", "airplane", "bicycle", "motorcycle", "umbrella",
              "backpack", "handbag", "suitcase", "chair", "couch", "skateboard", "surfboard", "snowboard",
              "kite", "tie", "bowl", "cup", "bench", "pizza", "banana", "dog", "cat", "horse", "elephant",
              "sheep", "cow", "bird", "bear", "zebra", "giraffe", "person"}
LOCKED_EDITS = {"78": "object", "124": "attribute", "1987": "attribute"}
AUDITED_CAPTIONS = {
    212628: ("a white teacup to the left of the foreground muffin", "a cobalt blue teacup to the left of the foreground muffin", "color"),
    316663: ("a white cup at the lower right beside a plate of food", "a red ceramic cup at the lower right beside a plate of food", "color"),
    324381: ("a peach recliner on the left in a furniture showroom", "a sage green recliner on the left in a furniture showroom", "color"),
    97849: ("a man in a pale plaid shirt holding a phone beside another man", "a man in a red plaid shirt holding a phone beside another man", "color"),
    444467: ("a woman in a pink wig on the left beside a man in sunglasses", "a woman in a bright blue wig on the left beside a man in sunglasses", "color"),
    53004: ("a woman in a purple top and pink pants standing on the left", "a woman in a green top and pink pants standing on the left", "color"),
    299273: ("a red sofa on the right beside a crouching person", "a cream sofa on the right beside a crouching person", "color"),
    135482: ("a muted green sofa to the left of a stone fireplace", "a burgundy sofa to the left of a stone fireplace", "color"),
    263111: ("a gray umbrella on the left over an outdoor market stall", "a bright blue umbrella on the left over an outdoor market stall", "color"),
    474963: ("a pink upholstered armchair on the right beside a sunlit window", "a dark green velvet armchair on the right beside a sunlit window", "material"),
    68176: ("a silver Ford parked to the right of a cyclist", "a bright yellow Ford parked to the right of a cyclist", "color"),
    127712: ("a clear drinking glass standing on a white plate", "a blue drinking glass standing on a white plate", "color"),
    84202: ("a peach armchair in the left foreground near a Christmas tree", "a navy armchair in the left foreground near a Christmas tree", "color"),
    471658: ("a blurry bowl behind a plate of sliced fruit", "a bright red bowl behind a plate of sliced fruit", "color"),
    545832: ("a gray pickup on the right behind a parking meter", "a bright blue pickup on the right behind a parking meter", "color"),
    386414: ("a white and gray cat sitting in a kitchen sink beside another cat", "an orange tabby sitting in a kitchen sink beside another cat", "color"),
    507776: ("the blue and white rear of a truck on a city street", "the bright yellow and white rear of a truck on a city street", "color"),
    211138: ("a large empty patterned bowl in the near corner of a tray of food", "a large empty white bowl in the near corner of a tray of food", "color"),
    484847: ("a brown leather armchair on the right beside a wooden table", "a tan woven-fabric armchair on the right beside a wooden table", "material"),
    541343: ("a bunch of ripe yellow bananas hanging above a market produce stall", "a bunch of unripe green bananas hanging above a market produce stall", "attribute"),
}


def binary(image, side=SIDE):
    return np.asarray(image.convert("L").resize((side, side), Image.Resampling.NEAREST)) > 127


def save_mask(region, path):
    Image.fromarray(region).save(path)
    return str(path.relative_to(ROOT))


def coco_id(name):
    return int(name.rsplit("_", 1)[-1])


def val_rows(validation):
    import pyarrow as pa

    with pa.memory_map(str(validation), "r") as stream:
        for batch in pa.ipc.open_stream(stream):
            for row in batch.to_pylist():
                if row["dataset"] in SPLITS and row["image_id"].startswith("COCO_"):
                    yield row


def instances(annotations, wanted):
    by_image, names = defaultdict(list), {}
    for split in ("train2014", "val2014"):
        data = json.loads((annotations / f"instances_{split}.json").read_bytes())
        names.update({cat["id"]: cat["name"] for cat in data["categories"]})
        for obj in data["annotations"]:
            if obj["image_id"] in wanted and isinstance(obj["segmentation"], list) and not obj["iscrowd"]:
                by_image[obj["image_id"]].append(obj)
        del data
    return by_image, names


def match_instances(objects, size, target):
    scale_x, scale_y = (SIDE / dim for dim in size)
    shapes = []
    for obj in objects:
        raster = Image.new("1", (SIDE, SIDE))
        draw = ImageDraw.Draw(raster)
        for polygon in obj["segmentation"]:
            draw.polygon([(x * scale_x, y * scale_y) for x, y in zip(polygon[::2], polygon[1::2])], fill=1)
        shapes.append(np.asarray(raster))
    if not shapes:
        raise ValueError("No eligible COCO instances")
    overlaps = [np.count_nonzero(shape & target) / np.count_nonzero(shape | target) for shape in shapes]
    match = max(range(len(shapes)), key=lambda idx: overlaps[idx])
    category = objects[match]["category_id"]
    distractor = np.zeros_like(target)
    for idx, (obj, shape) in enumerate(zip(objects, shapes)):
        if idx != match and obj["category_id"] == category:
            distractor |= shape
    return category, overlaps[match], distractor & ~target


def build_coco(args, output):
    masks, calib_masks = output / "coco_masks", output / "calib_masks"
    masks.mkdir(parents=True, exist_ok=True)
    calib_masks.mkdir(parents=True, exist_ok=True)
    locked = json.loads((PROBE / "manifest.json").read_text())
    report = json.loads((PROBE / "probe1b_cfg_flowedit.json").read_text())["per_image"]
    assert len(report) == 12 and report.keys() == locked["targets"].keys()
    validation = list(val_rows(args.validation))
    ids = {coco_id(row["image_id"]) for row in validation} | {coco_id(row["image_id"]) for row in report.values()}
    by_image, names = instances(args.coco_annotations, ids)
    edits, excluded = [], set()
    for key, row in report.items():
        original = locked["records"][key]
        path = PROBE / original["mask"]
        with Image.open(path) as image:
            target = binary(image)
            category, iou, distractor = match_instances(by_image[coco_id(row["image_id"])], image.size, target)
        assert original["image_id"] == row["image_id"] and locked["targets"][key] == row["target_caption"]
        edits.append(dict(id=key, coco_image_id=coco_id(row["image_id"]), category_name=names[category], locked=True,
                          image_path=original["path"], referring_prompt=original["expression"], edit_type=LOCKED_EDITS.get(key, "color"),
                          source_prompt=row["source_caption"], target_prompt=row["target_caption"], target_mask=str(path.relative_to(ROOT)),
                          distractor_mask=save_mask(distractor, masks / f"locked_{key}_distractor.png"),
                          target_area=target.mean(), distractor_area=distractor.mean(), coco_match_iou=iou))
        excluded.add(edits[-1]["coco_image_id"])
    random.Random(42).shuffle(validation)
    calibration, quota, categories = [], dict.fromkeys(SPLITS, 0), Counter()
    for edit_set in (True, False):
        for row in validation:
            name, dataset = row["image_id"], row["dataset"]
            key, image_id, expression = f"{dataset}_{row['id']}", coco_id(name), row["referential_expression"].strip()
            if image_id in excluded or len(expression) < 5 or (not edit_set and quota[dataset] == 100):
                continue
            with Image.open(io.BytesIO(row["mask"]["bytes"])) as image:
                target = binary(image)
            area = target.mean()
            image_path = Path("data/coco") / name.split("_")[1] / f"{name}.jpg"
            if not (ROOT / image_path).is_file():
                continue
            record = dict(id=key, coco_image_id=image_id, image_path=str(image_path), dataset=dataset,
                          referring_prompt=expression, target_area=area)
            if edit_set:
                if not (0.05 <= area <= 0.45) or len(by_image[image_id]) < 2:
                    continue
                category, iou, distractor = match_instances(by_image[image_id], (row["width"], row["height"]), target)
                category = names[category]
                if iou < 0.85 or distractor.mean() < 0.03 or category not in CATEGORIES or categories[category] >= 3:
                    continue
                if image_id not in AUDITED_CAPTIONS:
                    raise ValueError(f"Seeded selection changed. Audit captions for COCO image {image_id}.")
                source, destination, edit_type = AUDITED_CAPTIONS[image_id]
                edits.append(dict(record, category_name=category, locked=False, edit_type=edit_type,
                                  source_prompt=source, target_prompt=destination, coco_match_iou=iou,
                                  target_mask=save_mask(target, masks / f"{key}_target.png"), distractor_area=distractor.mean(),
                                  distractor_mask=save_mask(distractor, masks / f"{key}_distractor.png")))
                categories[category] += 1
            else:
                if not 0.04 <= area <= 0.55:
                    continue
                calibration.append(dict(record, target_mask=save_mask(target, calib_masks / f"{key}.png")))
                quota[dataset] += 1
            excluded.add(image_id)
            if (edit_set and len(edits) == 32) or sum(quota.values()) == 200:
                break
    assert sum(quota.values()) == 200 and len(edits) == 32 and len(excluded) == 232
    assert not ({row["coco_image_id"] for row in edits} & {row["coco_image_id"] for row in calibration})
    return edits, calibration


def pie_mask(encoded, size):
    runs = np.asarray(encoded.split(), dtype=np.int64).reshape(-1, 2)
    flat = np.zeros(size[0] * size[1], dtype=bool)
    for start, length in runs:
        if start < 0 or length < 0 or start + length > flat.size:
            raise ValueError(f"Invalid PIE mask span {(start, length)} for {size}")
        flat[start:start + length] = True
    return flat.reshape(size[1], size[0])


def build_pie(cache):
    import pyarrow.parquet as pq

    cache.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for split in PIE_DIRS:
        parquet = pq.ParquetFile(ROOT / "data/pie_bench_pp" / split / "V1-00000-of-00001.parquet")
        for batch in parquet.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                encoded, words = row["mask"] or "", json.loads(row["blended_words"] or "[]")
                actions = json.loads(row["edit_action"] or "{}")
                if len(encoded.split()) <= 2 or len(words) != 1 or any(a["edit_type"] in (8, 9) for a in actions.values()):
                    continue
                referent, sep, target_word = words[0].partition(",")
                referent = referent.strip()
                source, target = row["source_prompt"].strip(), " ".join(row["target_prompt"].translate(str.maketrans("", "", "[]")).split())
                if not all((referent, sep, target_word.strip(), source, target)) or referent.lower() in {"background", "foreground", "sky", "image", "style"} or "," in target_word:
                    continue
                with Image.open(io.BytesIO(row["image"]["bytes"])) as raw:
                    image = raw.convert("RGB")
                region = pie_mask(encoded, image.size)
                if not 0.03 <= region.mean() <= 0.65:
                    continue
                key = row["id"]
                if key in seen:
                    raise ValueError(f"Duplicate PIE-Bench++ ID {key}")
                seen.add(key)
                path = cache / f"{key}_source.png"
                image.save(path)
                rows.append(dict(id=key, dataset="pie_bench_pp", edit_type=split.split("_", 1)[1].rsplit("_", 1)[0],
                                 image_path=str(path.relative_to(ROOT)), referring_prompt=referent, source_prompt=source,
                                 target_prompt=target, target_mask=save_mask(region, cache / f"{key}_mask.png"),
                                 target_area=region.mean()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--coco-annotations", type=Path, default=(ROOT / "data/coco/train2014").resolve().parent / "annotations")
    args = parser.parse_args()
    args.validation = args.validation or next((ROOT / "hf_cache/datasets").rglob("steer_vi_t-validation.arrow"))
    out = OUT / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    edits, calibration = build_coco(args, OUT)
    pie = build_pie(OUT / "pie_bench_cache")
    for name, rows in zip(("route1b_coco_referring", "route3_calib_200", "route1b_pie_bench"), (edits, calibration, pie)):
        (out / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(f"{name}: {len(rows)}", flush=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    from probe_rae_killswitches import overlay, sheet

    panels = []
    for index in np.linspace(0, len(pie) - 1, 4, dtype=int):
        row = pie[index]
        image = Image.open(ROOT / row["image_path"])
        mask = Image.open(ROOT / row["target_mask"]).convert("L")
        panels.append((f"{row['id']} | {row['referring_prompt']} | {row['source_prompt']}", [image, overlay(image, mask)]))
    sheet(OUT / "pie_bench_cache/_sanity_check.png", ["Source", "Decoded PIE mask"], panels, side=224)


if __name__ == "__main__":
    main()
