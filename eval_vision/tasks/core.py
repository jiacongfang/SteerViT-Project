"""CORE conditional retrieval, retaining the upstream per-query top-k behavior."""

from collections import defaultdict

import numpy as np
import torch

from ..data import Unavailable, batches, open_image, parquet_files, parquet_rows

COLUMNS = ["scene", "image_id", "object", "prompt"]
KS = (1, 5)


def files_and_metadata(bench):
    files = parquet_files(bench.path("core"), "test")
    return files, dict(parquet_rows(files, COLUMNS))


def query_scores(features, positive_indices, variants, k):
    scores = []
    positives = set(positive_indices)
    for query in positive_indices:
        excluded = variants[query]
        valid = positives - set(excluded)
        if not valid:
            continue
        similarities = features[query] @ features.T
        for index in excluded:
            similarities[index] = -float("inf")
        selected = torch.topk(similarities, k=min(k, len(features))).indices.tolist()
        scores.append(sum(index in valid for index in selected) / k)
    return scores


def summary(scores):
    return {key: sum(values) / len(values) if values else None for key, values in scores.items()}


def with_drop(scores):
    values = summary(scores)
    correct, wrong = values["precision@1"], values["wrong_prompt_precision@1"]
    return {
        **values,
        "wrong_prompt_p@1_drop": correct - wrong if correct is not None and wrong is not None else None,
        "n_queries": len(scores["precision@1"]),
    }


def select_rows(metadata, limit):
    if limit is None or limit >= len(metadata):
        return list(metadata)
    by_scene = defaultdict(lambda: defaultdict(list))
    for index, row in metadata.items():
        by_scene[row["scene"]][row["image_id"]].append(index)
    # Keep all edited variants from at least two distinct source images per scene
    # when the budget permits. Very small caps focus on the first usable scene.
    selected = []
    groups = {scene: [by_scene[scene][name] for name in sorted(by_scene[scene])]
              for scene in sorted(by_scene)}
    active = []
    for scene, variants in groups.items():
        initial = [index for source in variants[:2] for index in source]
        if len(variants) >= 2 and len(initial) <= limit - len(selected):
            selected.extend(initial)
            active.append(scene)
    for source_offset in range(2, max(map(len, groups.values()))):
        for scene in active:
            if source_offset < len(groups[scene]):
                selected.extend(groups[scene][source_offset][:limit - len(selected)])
            if len(selected) >= limit:
                return sorted(selected)
    return sorted(selected or list(metadata)[:limit])


def evaluate(context):
    files, metadata = files_and_metadata(context.bench)
    selected = select_rows(metadata, context.max_samples)
    scenes = defaultdict(list)
    for index in selected:
        scenes[metadata[index]["scene"]].append(index)
    model = context.model
    rng = np.random.default_rng(context.seed)
    global_scores = defaultdict(list)
    results, scene_summary = {}, {}
    for scene, indices in sorted(scenes.items()):
        objects, image_variants = defaultdict(list), defaultdict(list)
        prompts = {}
        for position, index in enumerate(indices):
            row = metadata[index]
            obj = row["object"]
            objects[obj].append(position)
            image_variants[row["image_id"]].append(position)
            if prompts.setdefault(obj, row["prompt"]) != row["prompt"]:
                raise ValueError(f"Conflicting CORE prompts for {scene}/{obj}")
        variants = {position: group for group in image_variants.values() for position in group}
        images = (open_image(row["image"]) for _, row in parquet_rows(files, ["image"], indices))
        # Preserve upstream resize/crop, fp32 feature normalization and batch order.
        image_batches = [model.tensor(batch) for batch in batches(images, context.batch_size)]
        def encode(prompt):
            return torch.cat([model.encode_global(batch, prompt) for batch in image_batches])

        cached = {obj: encode(prompts[obj]) for obj in sorted(objects)} if model.mode != "unsteered" else {}
        neutral = encode(None) if not cached else None
        scene_scores = defaultdict(list)
        results[scene] = {}
        for obj in sorted(objects):
            wrong_options = sorted(objects.keys() - {obj})
            wrong = str(rng.choice(wrong_options)) if wrong_options else None
            feature = cached[obj] if cached else neutral
            scores = {f"precision@{k}": query_scores(feature, objects[obj], variants, k) for k in KS}
            scores["wrong_prompt_precision@1"] = (
                query_scores(cached[wrong] if cached else neutral, objects[obj], variants, 1)
                if wrong else []
            )
            if not scores["precision@1"]:
                continue
            results[scene][obj] = {**with_drop(scores), "prompt": prompts[obj],
                                   "wrong_prompt": prompts[wrong] if wrong else None}
            for key, values in scores.items():
                scene_scores[key].extend(values)
                global_scores[key].extend(values)
        if scene_scores:
            scene_summary[scene] = with_drop(scene_scores)
    if not global_scores:
        raise Unavailable("CORE sample cap left no query with a distinct same-object image")
    return {"dataset": "JonaRuthardt/CORE", "split": "test", "n_images": len(selected),
            "global": with_drop(global_scores), "scene_summary": scene_summary,
            "per_scene": results, "source": "SUN397 (CORE inpainted variants)",
            "wrong_prompt_protocol": "One seeded random alternative object per scene/object"}
