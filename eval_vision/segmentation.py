"""Spatial preprocessing and segmentation metric helpers."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import batches, open_image
from .metrics import intersection_union, mean, pixel_metrics


def resize_mask(mask, size):
    height, width = size
    if not isinstance(mask, Image.Image):
        mask = Image.fromarray(np.asarray(mask))
    return np.asarray(mask.resize((width, height), Image.Resampling.NEAREST))


def patch_presence(mask, model):
    mask = torch.from_numpy((resize_mask(mask, model.image_size) > 0).copy())
    return F.max_pool2d(mask.float()[None, None], model.patch_size).flatten().bool().numpy()


def upsample(maps, grid, size):
    maps = maps.reshape(-1, 1, *grid)
    return F.interpolate(maps, size=size, mode="bilinear", align_corners=False)[:, 0]


def binary_segmentation(model, rows, batch_size, threshold=0.5):
    """Score independent image-prompt-mask examples on their native pixel grids."""
    scores, targets, ious, errors = [], [], [], []
    for group in batches(rows, batch_size):
        images, prompts, masks = zip(*group, strict=True)
        images = model.tensor([open_image(image) if not isinstance(image, Image.Image) else image
                               for image in images], spatial=True)
        prediction = model.predict_heatmaps(images, prompts)
        for probability, mask in zip(prediction.sigmoid.cpu(), masks, strict=True):
            mask = np.asarray(mask, dtype=bool)
            score = upsample(probability, model.grid(), mask.shape)[0].numpy()
            intersection, union = intersection_union(score >= threshold, mask)
            ious.append(intersection / union if union else 1.0)
            errors.append(float(np.abs(score - mask).mean()))
            scores.append(score.ravel())
            targets.append(mask.ravel())
    if not scores:
        return {"n_samples": 0}
    return {
        **pixel_metrics(np.concatenate(scores), np.concatenate(targets)),
        "IoU": mean(ious), "MAE": mean(errors), "n_samples": len(scores),
    }


def _rle_counts(encoded):
    if isinstance(encoded, list):
        return encoded
    if isinstance(encoded, bytes):
        encoded = encoded.decode("ascii")
    counts = []
    value = shift = 0
    for token in encoded:
        code = ord(token) - 48
        value |= (code & 31) << shift
        shift += 5
        if not code & 32:
            if code & 16:
                value |= -1 << shift
            counts.append(value + (counts[-2] if len(counts) > 2 else 0))
            value = shift = 0
    if shift:
        raise ValueError("Incomplete COCO RLE")
    return counts


def _polygon_pixels(canvas, polygon):
    """Rasterize filled polygons at pixel centers for the dependency-free path."""
    xy = np.asarray(polygon, dtype=float).reshape(-1, 2)
    if len(xy) < 3:
        return
    height, width = canvas.shape
    start, stop = max(0, int(np.floor(xy[:, 1].min()))), min(height, int(np.ceil(xy[:, 1].max())))
    previous = np.roll(xy, 1, axis=0)
    for y in range(start, stop):
        yy = y + 0.5
        active = (xy[:, 1] > yy) != (previous[:, 1] > yy)
        a, b = xy[active], previous[active]
        xs = np.sort(a[:, 0] + (yy - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
        for left, right in zip(xs[::2], xs[1::2], strict=True):
            x0 = max(0, int(np.ceil(left - 0.5)))
            x1 = min(width, int(np.ceil(right - 0.5)))
            canvas[y, x0:x1] = True


def coco_mask(segmentation, size):
    """Decode COCO polygons and compressed/uncompressed RLE."""
    height, width = size
    if not segmentation:
        return np.zeros(size, dtype=bool)
    try:
        from pycocotools import mask as api
    except ImportError:
        api = None
    polygons = isinstance(segmentation, list)
    if api is not None:
        if polygons:
            segmentation = api.merge(api.frPyObjects(segmentation, height, width))
        elif isinstance(segmentation["counts"], list):
            segmentation = api.frPyObjects(segmentation, height, width)
        return api.decode(segmentation).astype(bool)
    if polygons:
        result = np.zeros(size, dtype=bool)
        for polygon in segmentation:
            _polygon_pixels(result, polygon)
        return result
    if tuple(segmentation["size"]) != tuple(size):
        raise ValueError("COCO RLE size differs from image dimensions")
    counts = _rle_counts(segmentation["counts"])
    result = np.zeros(height * width, dtype=bool)
    offset = 0
    for index, count in enumerate(counts):
        if count < 0:
            raise ValueError("Negative COCO RLE run length")
        if index % 2:
            result[offset:offset + count] = True
        offset += count
    if offset != result.size:
        raise ValueError("COCO RLE length differs from image dimensions")
    return result.reshape(size, order="F")


def padded_tile(image, mask, side):
    width, height = image.size
    canvas_side = max(width, height)
    offset = ((canvas_side - width) // 2, (canvas_side - height) // 2)
    rgb = Image.new("RGB", (canvas_side, canvas_side))
    labels = Image.new("L", rgb.size, 255)
    rgb.paste(image, offset)
    labels.paste(mask, offset)
    return (rgb.resize((side, side), Image.Resampling.BICUBIC),
            labels.resize((side, side), Image.Resampling.NEAREST))
