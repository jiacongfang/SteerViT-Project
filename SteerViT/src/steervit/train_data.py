import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

import datasets

from .train_utils import JointImageMaskAugment


def normalize_dataset_name(name):
    return re.sub(r"[\s_-]+", " ", name.strip().casefold())


def load_referential_split(repo_id, split):
    try:
        return datasets.load_dataset(repo_id, split=split)
    except ConnectionError:
        if not HF_HUB_OFFLINE and not datasets.config.HF_DATASETS_OFFLINE:
            raise
        # A cached Hub snapshot can be present before Datasets has built its Arrow cache.
        snapshot = Path(snapshot_download(repo_id, repo_type="dataset", local_files_only=True))
        shards = sorted(snapshot.glob(f"data/{split}-*-of-*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No {split!r} annotation shards in {snapshot}")
        shard_count = int(shards[-1].stem.rsplit("-of-", 1)[1])
        expected = [f"{split}-{index:05d}-of-{shard_count:05d}.parquet" for index in range(shard_count)]
        if [path.name for path in shards] != expected or not all(path.is_file() for path in shards):
            raise FileNotFoundError(f"Incomplete {split!r} annotation snapshot in {snapshot}")
        return datasets.load_dataset("parquet", data_files={split: [str(path) for path in shards]},
                                     split=split)


def get_coco_path(coco_path, img_id):
    if not img_id.endswith('.jpg'):
        img_id += '.jpg'
    image_path = os.path.join(coco_path, img_id.split("_")[1], img_id)
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"COCO image not found: {image_path}")
    return image_path

def get_visual_genome_path(vg_path, img_id):
    if not img_id.endswith('.jpg'):
        img_id += '.jpg'
    image_path_1 = os.path.join(vg_path, "VG_100K", img_id)
    image_path_2 = os.path.join(vg_path, "VG_100K_2", img_id)
    if os.path.isfile(image_path_1):
        return image_path_1
    elif os.path.isfile(image_path_2):
        return image_path_2
    else:
        raise FileNotFoundError(f"Visual Genome image not found: {image_path_1} or {image_path_2}")

def get_mapillary_path(mapillary_path, img_id):
    if not img_id.endswith('.jpg'):
        img_id += '.jpg'
    image_path = os.path.join(mapillary_path, img_id)
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Mapillary image not found: {image_path}")
    return image_path

class ReferentialSegmentationDataset(Dataset):
    def __init__(self, config, split, transforms=None, img_res=None, patch_size=None,
                 allowed_datasets=None, color_guard=False):
        self.config = config
        self.split = split
        self.dataset = load_referential_split(self.config.dataset, split)
        if allowed_datasets is None:
            allowed_datasets = config.get("allowed_datasets")
        if allowed_datasets is not None:
            if not isinstance(allowed_datasets, Sequence) or isinstance(allowed_datasets, str) or any(
                not isinstance(name, str) or not name.strip() for name in allowed_datasets
            ):
                raise ValueError("data.allowed_datasets must be a list of nonempty dataset names or prefixes")
            prefixes = tuple(normalize_dataset_name(name) for name in allowed_datasets)
            allow_coco = any(prefix in ("coco", "ms coco", "mscoco") for prefix in prefixes)

            def keep_batch(names, image_ids):
                return [
                    normalize_dataset_name(name).startswith(prefixes)
                    or (allow_coco and image_id.startswith("COCO"))
                    for name, image_id in zip(names, image_ids)
                ]

            total = len(self.dataset)
            self.dataset = self.dataset.filter(
                keep_batch,
                input_columns=["dataset", "image_id"],
                batched=True,
                keep_in_memory=True,
            )
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(
                    f"DATASET FILTER [{split}] kept {len(self.dataset):,}/{total:,}, "
                    f"skipped {total - len(self.dataset):,}, allowed {list(allowed_datasets)}",
                    flush=True,
                )
            if not len(self.dataset):
                raise ValueError(f"data.allowed_datasets removed every example in {split!r}")
        self.transforms = transforms

        self.patch_size = patch_size
        self.img_res = img_res
        self.color_guard = color_guard
        self.joint_augment = None
        if img_res:
            self.setup_augmentation(patch_size, img_res)

    def setup_augmentation(self, patch_size, img_res):
        self.patch_size = patch_size
        self.img_res = img_res
        self.joint_augment = JointImageMaskAugment(split=self.split, img_res=img_res, color_guard=self.color_guard)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        dataset_name = normalize_dataset_name(item["dataset"])

        # Load image depending on the dataset
        if item["image_id"].startswith("COCO"):
            image_path = get_coco_path(os.path.expandvars(self.config.mscoco), item["image_id"])
        elif "visual genome" in dataset_name:
            image_path = get_visual_genome_path(os.path.expandvars(self.config.visual_genome), item["image_id"])
        elif "mapillary" in dataset_name:
            image_path = get_mapillary_path(os.path.expandvars(self.config.mapillary), item["image_id"])
        else:
            raise NotImplementedError(f"Unknown dataset: {item['dataset']}")

        image = Image.open(image_path).convert("RGB")

        target = item["mask"].convert("1")

        if self.joint_augment:
            image, target = self.joint_augment(image, target, item["referential_expression"])
        if self.transforms:
            image = self.transforms(image)

        if self.patch_size is not None:
            target_patch = F.avg_pool2d(
                target.float()[None, None],  # (1, 1, H, W)
                kernel_size=self.patch_size,
                stride=self.patch_size,
            ).flatten().float()
            target_patch_raw = target_patch
            denom = target_patch.sum()
            if denom > 0:
                target_patch = target_patch / denom

        else:
            target_patch = target_patch_raw = None

        return {
            "image": image,
            "prompt": item["referential_expression"],
            "image_id": item["image_id"],
            "target_pixel_wise": target,
            "target_patch_wise": target_patch,
            "target_patch_raw": target_patch_raw,
            "dataset": item["dataset"]
        }
