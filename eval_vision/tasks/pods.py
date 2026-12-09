"""PODS frozen instance discrimination with a fixed reference gallery."""

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import ndcg_score

from ..data import Unavailable, batches, open_image, parquet_files, parquet_rows, read_json, require, stratified
from ..metrics import mean, retrieval_pr_auc


def _name_description(label, superclass):
    descriptor = label.split("_", 1)[-1].replace("_", " ")
    return f"the {descriptor} {superclass}"


def evaluate(context):
    root = context.bench.path("pods")
    info = read_json(require(root / "pods_info.json"))
    require(root / "pods_image_annos.json")
    descriptions_path = context.pods_descriptions or root / "descriptions.json"
    descriptions = read_json(descriptions_path) if descriptions_path.is_file() else {}
    if context.pods_descriptions and not descriptions:
        raise Unavailable(f"PODS description file has no prompts: {descriptions_path}")
    model = context.model
    train, test = parquet_files(root, "train"), parquet_files(root, "test")
    categories = info["class_to_sc"]
    splits = info["class_to_split"]
    # The snapshot calls the 70 main evaluation instances "train" and
    # reserves 30 "val" instances. Images still use separate ref/test shards.
    test_split = "test" if "test" in splits.values() else "train"
    test_classes = {label for label, split in splits.items() if split == test_split}

    def metadata(files):
        return [(i, row["label"]) for i, row in parquet_rows(files, ["label"])
                if row["label"] in test_classes]

    refs, queries = metadata(train), metadata(test)
    queries = stratified(queries, context.max_samples, lambda row: row[1], context.seed)
    by_category = defaultdict(list)
    for index, label in queries:
        by_category[categories[label]].append((index, label))
    if not by_category:
        raise Unavailable("No PODS instance test examples")

    def transformed(files, indices):
        return {i: model.tensor(open_image(row["image"]))[0]
                for i, row in parquet_rows(files, ["image"], indices)}

    def encode(images, prompt):
        return torch.cat([model.encode_global(torch.stack(group), prompt)
                          for group in batches(images, context.batch_size)])

    result = {"coarse": {}, "descriptive": {}}
    for category, query_rows in sorted(by_category.items()):
        targets = {label for _, label in query_rows}
        references = [(i, label) for i, label in refs if label in targets]
        query_pixels = transformed(test, [i for i, _ in query_rows])
        ref_pixels = transformed(train, [i for i, _ in references])
        originals = [ref_pixels[i] for i, _ in references]
        gallery = [query_pixels[i] for i, _ in query_rows]
        coarse_query = encode(gallery, f"the {category}")
        coarse_refs = encode(originals, f"the {category}")
        for label in sorted(targets):
            truth = np.asarray([name == label for _, name in query_rows])
            matches = [i for i, (_, name) in enumerate(references) if name == label]
            if truth.all() or not matches:
                continue
            prompt = descriptions.get(label, _name_description(label, category))
            for kind in result:
                if kind == "coarse" or model.mode == "unsteered":
                    q, r = coarse_query, coarse_refs[matches]
                else:
                    q, r = encode(gallery, prompt), encode([originals[i] for i in matches], prompt)
                scores = (q @ r.T).max(dim=1).values.cpu().numpy()
                result[kind][label] = {
                    "PR-AUC": retrieval_pr_auc(scores, truth),
                    "NDCG": float(ndcg_score(truth[None], scores[None])),
                    "n_test": len(truth), "n_positive": int(truth.sum()),
                    "prompt": f"the {category}" if kind == "coarse" else prompt,
                }
    if not result["coarse"]:
        raise Unavailable("PODS sample selection needs at least two instances from one superclass")
    return {**{kind: {"PR-AUC": mean(row["PR-AUC"] for row in values.values()),
                      "NDCG": mean(row["NDCG"] for row in values.values()),
                      "n_instances": len(values), "by_instance": values}
               for kind, values in result.items()},
            "description_source": str(descriptions_path) if descriptions else "PODS instance names",
            "n_test_images": len(queries), "instance_metadata_split": test_split,
            "ranking_pool": "same superclass; non-validation instances"}
