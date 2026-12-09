"""Frozen global features and deterministic GPU-capable linear probes."""

import csv
from collections import Counter

import torch
import torch.nn.functional as F

from ..data import Unavailable, batches, open_image, parquet_files, parquet_rows, require, stratified


def waterbirds(root):
    with require(root / "metadata.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    def split(number):
        def images(indices):
            yield from ((index, open_image(root / rows[index]["img_filename"])) for index in indices)

        labels = {i: (int(row["y"]), int(row["place"])) for i, row in enumerate(rows)
                  if int(row["split"]) == number}
        return labels, images

    return split(0), split(2)


def cars(root):
    def split(name):
        files = parquet_files(root, name)
        labels = {i: (row["label"], None) for i, row in parquet_rows(files, ["label"])}

        def images(indices):
            for i, row in parquet_rows(files, ["image"], indices):
                yield i, open_image(row["image"])

        return labels, images

    return split("train"), split("test")


def imagewoof(root):
    if (root / "imagewoof2").is_dir():
        root = root / "imagewoof2"
    classes = {path.name: i for i, path in enumerate(sorted(require(root / "train").iterdir()))
               if path.is_dir()}

    def split(name):
        files = sorted(path for path in require(root / name).glob("*/*")
                       if path.parent.name in classes and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
        labels = {i: (classes[path.parent.name], None) for i, path in enumerate(files)}

        def images(indices):
            yield from ((index, open_image(files[index])) for index in indices)

        return labels, images

    return split("train"), split("val")


def _features(context, partition, prompt, selection=None):
    labels, images = partition
    indices = list(labels) if selection is None else list(selection)
    if not indices:
        raise Unavailable("Linear probe split has no examples")
    feature_batches, observed = [], []
    for batch in batches(images(sorted(indices)), context.batch_size):
        ids, pixels = zip(*batch, strict=True)
        feat = context.model.encode_global(pixels, prompt, normalize=False)
        feature_batches.append(feat.cpu())
        observed.extend(ids)
    return torch.cat(feature_batches), [labels[i] for i in observed]


def _probe(context, train, test):
    train_features, train_labels = train
    test_features, test_labels = test
    device = context.model.device
    train_features, test_features = train_features.to(device), test_features.to(device)
    label_map = {label: j for j, label in enumerate(sorted({y for y, _ in train_labels}))}
    train_y = torch.tensor([label_map[y] for y, _ in train_labels], device=device)
    test_y = torch.tensor([label_map.get(y, -1) for y, _ in test_labels], device=device)
    if len(label_map) < 2:
        raise Unavailable("Linear probe requires at least two training classes")
    generator = torch.Generator(device=device).manual_seed(context.seed)
    # Zero initialization gives a deterministic multinomial L2-regularized probe.
    weights = torch.zeros((len(label_map), train_features.shape[1]), device=device, requires_grad=True)
    bias = torch.zeros(len(label_map), device=device, requires_grad=True)
    optimizer = torch.optim.AdamW([weights, bias], lr=0.001, weight_decay=0.01)
    for _ in range(context.probe_epochs):
        for indices in torch.randperm(len(train_y), device=device, generator=generator).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(F.linear(train_features[indices], weights, bias), train_y[indices])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        correct = (F.linear(test_features, weights, bias).argmax(dim=1) == test_y).cpu()
    return correct.tolist()


def _evaluate_dataset(context, load, root, prompt):
    train, test = load(root)
    test_labels = test[0]
    train_ids = stratified(list(train[0]), context.max_samples, train[0].__getitem__, context.seed)
    trained = {train[0][i][0] for i in train_ids}
    test_pool = [i for i, label in test_labels.items() if label[0] in trained]
    if context.max_samples is None and len(test_pool) != len(test_labels):
        raise ValueError("Test split contains classes absent from probe training")
    test_ids = stratified(test_pool, context.max_samples, test_labels.__getitem__, context.seed)
    train_features = _features(context, train, prompt, train_ids)
    test_features = _features(context, test, prompt, test_ids)
    correct = _probe(context, train_features, test_features)
    result = {"Average Acc": sum(correct) / len(correct), "n_train": len(train_ids),
              "n_test": len(test_ids), "classes": len(trained), "epochs": context.probe_epochs,
              "prompt": prompt}
    if load is waterbirds:
        counts = Counter(test_features[1])
        hits = Counter(label for good, label in zip(correct, test_features[1], strict=True) if good)
        groups = {(bird, background): hits[bird, background] / counts[bird, background]
                  if counts[bird, background] else None for bird in range(2) for background in range(2)}
        original = Counter(train[0].values())
        result["WGA"] = min(groups.values()) if all(value is not None for value in groups.values()) else None
        result["train_group_weighted_acc"] = (
            sum(original[key] * value for key, value in groups.items()) / sum(original.values())
            if result["WGA"] is not None else None
        )
        result["by_group"] = {f"bird={bird},background={background}": {
            "accuracy": score, "n": counts[bird, background],
        } for (bird, background), score in groups.items()}
    return result


def evaluate(context):
    outputs = {}
    for name, loader, prompt in (
        ("waterbirds", waterbirds, "the bird"),
        ("stanford_cars", cars, "the car"),
        ("imagewoof", imagewoof, "the dog"),
    ):
        try:
            outputs[name] = _evaluate_dataset(context, loader, context.bench.path(name), prompt)
        except Unavailable as error:
            outputs[name] = {"status": "skipped", "reason": str(error)}
    return outputs
