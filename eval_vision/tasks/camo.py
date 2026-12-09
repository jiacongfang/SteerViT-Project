"""Zero-shot CAMO test segmentation."""

from ..data import Unavailable, open_image, read_json, require
from ..segmentation import binary_segmentation


def evaluate(context):
    root = context.bench.path("camo")
    root = root / "Test" if (root / "Test").is_dir() else root
    images = require(root / "Images")
    masks = require(root / "GT")
    categories = read_json(root / "categories.json") if (root / "categories.json").is_file() else {}
    mask_index = {path.stem: path for path in masks.iterdir() if path.suffix.lower() == ".png"}
    pairs = [(path, mask_index[path.stem]) for path in sorted(images.iterdir())
             if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.stem in mask_index]
    if not pairs:
        raise Unavailable("CAMO contains no matching test image and mask pairs")
    if len(pairs) != len(mask_index):
        raise Unavailable(f"CAMO has {len(mask_index) - len(pairs)} masks without test images")

    def rows():
        for image, mask in pairs[:context.max_samples]:
            category = categories.get(image.stem) or "object"
            yield image, f"the camouflaged {category}", open_image(mask, "L").point(lambda x: x > 127, mode="1")

    return binary_segmentation(context.model, rows(), context.batch_size)
