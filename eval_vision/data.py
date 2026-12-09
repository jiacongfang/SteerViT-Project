"""Local benchmark resolution, image loading, and train-image exclusions."""

import io
import json
import re
from collections import defaultdict, deque
from functools import cached_property
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image


class Unavailable(RuntimeError):
    """A required local dataset or protocol asset is unavailable."""


def read_json(path):
    return json.loads(Path(path).read_text())


def require(path):
    if not path.exists():
        raise Unavailable(f"Missing {path}")
    return path


class Benchmarks:
    def __init__(self, root):
        self.root = Path(root).absolute()
        self.manifest_path = self.root / "manifest.json"
        self.manifest = read_json(self.manifest_path) if self.manifest_path.is_file() else {}

    def entry(self, *names):
        for container in (self.manifest.get("benchmarks", {}), self.manifest.get("datasets", {}), self.manifest):
            if isinstance(container, list):
                container = {e.get("name", e.get("id")): e for e in container}
            for name in names:
                if name in container:
                    value = container[name]
                    return {"path": value} if isinstance(value, str) else value
        return {}

    def local_path(self, value):
        value = Path(value)
        if value.is_absolute():
            return value
        if value.parts and value.parts[0] == self.root.name:
            return self.root.parent / value
        return self.root / value

    def path(self, name, *aliases):
        info = self.entry(name, *aliases)
        status = str(info.get("status", "")).lower()
        if info.get("available") is False or status in {"unavailable", "missing", "blocked"}:
            raise Unavailable(f"{name}: {info.get('reason', info.get('notes', status or 'unavailable'))}")
        for key in ("path", "root", "local_path", "directory", "location"):
            if isinstance(info.get(key), str):
                return require(self.local_path(info[key]))
        for candidate in (name, *aliases):
            path = self.root / candidate
            if path.exists():
                return path
        raise Unavailable(f"Missing local dataset {name} in {self.root}")

    def evaluation_path(self, name, fallback):
        value = self.entry(name).get("evaluation_path")
        return self.local_path(value) if isinstance(value, str) else fallback

    def exclusion_file(self, name):
        info = self.manifest.get("leakage", {})
        value = info.get(name) if isinstance(info, dict) else None
        training = self.manifest.get("training", {})
        if name == "train_image_ids":
            value = training.get("ids_path", value)
        elif name == "vg_coco_image_ids":
            value = training.get("vg_crosswalk", {}).get("file", value)
        return self.local_path(value) if isinstance(value, str) else self.root / f"{name}.json"

    @cached_property
    def train_ids(self):
        path = require(self.exclusion_file("train_image_ids"))
        content = read_json(path)
        if "exclusion_image_ids" in content:
            values = content["exclusion_image_ids"]
            ids = {space: {int(x) for x in _namespace(values, space)} for space in ("coco", "vg")}
        else:
            values = content.get("native_image_ids", content)
            ids = {space: {image_id(x) for x in _namespace(values, space)} for space in ("coco", "vg")}
            crosswalk = read_json(require(self.exclusion_file("vg_coco_image_ids")))
            for vg, coco in crosswalk.items():
                if int(vg) in ids["vg"] or int(coco) in ids["coco"]:
                    ids["vg"].add(int(vg))
                    ids["coco"].add(int(coco))
        if not ids["coco"] or not ids["vg"]:
            raise ValueError(f"Incomplete COCO/VG image exclusions in {path}")
        return ids

    def exclude_training(self, rows, key):
        kept = []
        identities = set()
        removed = 0
        for row in rows:
            namespace, identifier = key(row)
            identity = (namespace, image_id(identifier))
            if identity[1] in self.train_ids[namespace]:
                removed += 1
            else:
                kept.append(row)
                identities.add(identity)
        overlap = sum(identifier in self.train_ids[namespace] for namespace, identifier in identities)
        if overlap:
            raise AssertionError(f"{overlap} evaluation images overlap SteerViT training")
        return kept, {
            "checked_rows": len(kept) + removed,
            "excluded_training_rows": removed,
            "eligible_unique_images": len(identities),
            "remaining_train_overlap": overlap,
            "exclusions": str(self.exclusion_file("train_image_ids")),
        }


def _namespace(values, space):
    if space == "vg":
        for name in ("vg", "visual_genome", "visual genome"):
            if name in values:
                return values[name]
    return values[space]


def image_id(value):
    match = re.search(r"(\d+)(?:\.[a-z]+)?$", str(value), re.IGNORECASE)
    if match is None:
        raise ValueError(f"Unrecognized COCO/VG image identity: {value!r}")
    return int(match.group(1))


def parquet_files(root, split):
    if root.is_file():
        return [root]
    files = sorted(root.glob(f"data/{split}-*.parquet")) or sorted(root.glob(f"{split}*.parquet"))
    if not files:
        raise Unavailable(f"No {split} Parquet files in {root}")
    match = re.fullmatch(r".*-(\d{5})-of-(\d{5})", files[0].stem)
    if match:
        total = int(match[2])
        if len(files) != total or any(
            not file.stem.endswith(f"-{i:05d}-of-{total:05d}") for i, file in enumerate(files)
        ):
            raise Unavailable(f"Incomplete {split} Parquet shards in {root}")
    return files


def parquet_rows(files, columns, indices=None, batch_size=16):
    """Yield rows in physical order. Skip image row groups outside a bounded subset."""
    import pyarrow.parquet as pq

    wanted = iter(sorted(set(indices))) if indices is not None else None
    next_index = next(wanted, None) if wanted is not None else None
    offset = 0
    for path in files:
        parquet = pq.ParquetFile(path)
        if wanted is None:
            for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
                for row in batch.to_pylist():
                    yield offset, row
                    offset += 1
            continue
        for group in range(parquet.num_row_groups):
            if next_index is None:
                return
            stop = offset + parquet.metadata.row_group(group).num_rows
            if next_index >= stop:
                offset = stop
                continue
            for batch in parquet.iter_batches(batch_size=batch_size, row_groups=[group], columns=columns):
                end = offset + batch.num_rows
                while next_index is not None and next_index < end:
                    yield next_index, {name: batch.column(i)[next_index - offset].as_py()
                                      for i, name in enumerate(columns)}
                    next_index = next(wanted, None)
                offset = end
                if next_index is None:
                    return
                if next_index >= stop:
                    offset = stop
                    break
    if next_index is not None:
        raise IndexError(f"Parquet row {next_index} is outside the local shards")


def open_image(value, mode="RGB"):
    if isinstance(value, dict):
        source = io.BytesIO(value["bytes"]) if value.get("bytes") is not None else value["path"]
    else:
        source = value
    with Image.open(source) as image:
        return image.convert(mode) if mode is not None else image.copy()


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


def stratified(rows, limit, key, seed=42):
    """Round-robin over deterministically shuffled strata for a bounded run."""
    if limit is None or limit >= len(rows):
        return list(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    rng = np.random.default_rng(seed)
    groups = sorted(grouped, key=str)
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(grouped[group])
    queues = deque(deque(grouped[group]) for group in groups)
    selected = []
    while len(selected) < limit:
        queue = queues.popleft()
        selected.append(queue.popleft())
        if queue:
            queues.append(queue)
    return selected


def limited(rows, size):
    return rows if size is None else islice(rows, size)
