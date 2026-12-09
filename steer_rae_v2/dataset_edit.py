"""Local paired-edit parquet readers, benchmark exclusions and mmap latent shards."""

from bisect import bisect_right
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def read_image(value, base=None, mode="RGB"):
    if isinstance(value, dict):
        value = value.get("bytes") or value["path"]
    if isinstance(value, bytes):
        value = io.BytesIO(value)
    elif isinstance(value, (str, Path)) and base is not None:
        value = Path(base) / value
    with Image.open(value) as image:
        return image.convert(mode)


def resize_rgb(image):
    return image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)


def image_hash(image):
    return hashlib.sha256(resize_rgb(image).tobytes()).hexdigest()


def pixels(image):
    return torch.from_numpy(np.array(resize_rgb(image))).permute(2, 0, 1).float() / 127.5 - 1


ALIASES = {
    "source": ("source_img", "source_image", "input_image", "original_image", "image"),
    "target": ("target_img", "edited_img", "edited_image", "target_image", "output_image"),
    "instruction": ("instruction", "prompt", "edit_prompt", "editing_prompt", "edit_instruction"),
    "mask": ("mask_img", "mask_image", "mask"),
    "caption": ("output_caption", "target_caption", "edited_caption"),
    "img_id": ("img_id", "image_id"),
    "turn_index": ("turn_index",),
}


def parquet_rows(path, fields=("source", "target", "instruction", "mask"), rank=0, world=1):
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    names = file.schema_arrow.names
    columns = {key: next((alias for alias in ALIASES[key] if alias in names), None) for key in fields}
    for key in {"source", "target", "instruction"}.intersection(fields):
        if columns[key] is None:
            raise ValueError(f"{path} has no {key} column in {names}")
    for group in range(rank, file.num_row_groups, world):
        index = 0
        for batch in file.iter_batches(batch_size=16, row_groups=[group],
                                       columns=[col for col in columns.values() if col]):
            for row in batch.to_pylist():
                yield f"{path.stem}:{group}:{index}", {key: row.get(col) for key, col in columns.items()}
                index += 1


def coco_manifest(root):
    choices = ("outputs/route1b_steer_rae/manifests/coco_referring_v1.json",
               "outputs/steer_rae_eval/manifests/route1b_coco_referring.json")
    return next((root / name for name in choices if (root / name).is_file()), root / choices[0])


def manifest_rows(path):
    value = json.loads(path.read_text())
    if isinstance(value, list):
        return value
    for key in ("records", "samples", "rows", "examples"):
        if isinstance(value.get(key), list):
            return value[key]
    raise ValueError(f"Unsupported manifest layout: {path}")


def heldout_hashes(root):
    root = Path(root)
    test = sorted((root / "data/magicbrush/data").glob("test-*.parquet"))
    pictures = [file for file in (root / "data/pie_bench/annotation_images").rglob("*")
                if file.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    if not test or not pictures:
        raise FileNotFoundError("Leak filtering requires MagicBrush test parquet and PIE source images")
    indices = [re.match(r"test-(\d+)-of-(\d+)", path.name) for path in test]
    if any(indices):
        if not all(indices) or len({match[2] for match in indices}) != 1:
            raise ValueError("Inconsistent MagicBrush test shard names")
        if {int(match[1]) for match in indices} != set(range(int(indices[0][2]))):
            raise ValueError("Incomplete MagicBrush test mirror for leak filtering")
    mapping = root / "data/pie_bench/mapping_file.json"
    if mapping.is_file():
        required = {root / "data/pie_bench/annotation_images" / row["image_path"]
                    for row in json.loads(mapping.read_text()).values()}
        if not required.issubset(pictures):
            raise ValueError("Incomplete PIE source mirror for leak filtering")
    excluded = {}
    for path in test:
        for _, row in parquet_rows(path, ("source",)):
            excluded[image_hash(read_image(row["source"], path.parent))] = "magicbrush_test"
    for path in pictures:
        excluded[image_hash(read_image(path))] = "pie_bench"
    manifest = coco_manifest(root)
    if manifest.exists():
        for row in manifest_rows(manifest):
            excluded[image_hash(read_image(row["image_path"], root))] = "coco_referring"
    return excluded


class EditLatents(Dataset):
    def __init__(self, directory, split="train", include_pixels=True):
        self.directory = Path(directory)
        index = json.loads((self.directory / "index.json").read_text())
        self.shards = [entry for entry in index["shards"] if entry["split"] == split]
        self.ends = np.cumsum([entry["count"] for entry in self.shards]).tolist()
        self.include_pixels = include_pixels
        if not self.ends:
            raise ValueError(f"No {split} shards in {directory}")

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=4)
    def _load(self, filename):
        return torch.load(self.directory / filename, mmap=True, map_location="cpu", weights_only=True)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard = bisect_right(self.ends, index)
        local = index - (self.ends[shard - 1] if shard else 0)
        data = self._load(self.shards[shard]["file"])
        item = {"z_src": data["z_src"][local], "z_tgt": data["z_tgt"][local],
                "bg_patch_mask": data["bg_mask_16x16"][local], "instructions": data["instruction"][local]}
        if self.include_pixels:
            start, end = data["png_offsets"][local:local + 2]
            image = read_image(data["png_data"][start:end].numpy().tobytes())
            item["src_images"] = pixels(image)
        return item
