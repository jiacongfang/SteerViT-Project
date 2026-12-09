import random
import re

import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def absent_pairs(image_ids, prompts, ratio, rng=random):
    if ratio == 0:
        return [], []
    if not 0 < ratio <= 1:
        raise ValueError("neg_ratio must be between zero and one")
    content = [set(re.findall(r"[a-z]+", prompt.casefold())) - ENGLISH_STOP_WORDS for prompt in prompts]
    donors = [index for index, words in enumerate(content) if len(words) >= 3]
    sources, queries = [], []
    limit = max(1, int(len(prompts) * ratio))
    for source in rng.sample(range(len(prompts)), len(prompts)):
        candidates = [donor for donor in donors if image_ids[source] != image_ids[donor]
                      and content[source].isdisjoint(content[donor])]
        if candidates:
            sources.append(source)
            queries.append(rng.choice(candidates))
            if len(sources) == limit:
                break
    return sources, queries


def _crop_axis(occupied):
    length = occupied.size(1)
    positions = torch.arange(length, device=occupied.device)
    lower = torch.where(occupied, positions, length).amin(dim=1)
    upper = torch.where(occupied, positions + 1, 0).amax(dim=1)
    span = ((upper - lower) * 1.24).clamp(min=min(48, length), max=length)
    start = torch.minimum(((upper + lower - span) / 2).clamp_min(0), length - span)
    return span / length, (2 * start + span) / length - 1


@torch.no_grad()
def virtual_crops(images, masks):
    valid = masks.sum(dim=(-1, -2)) >= 16
    masks = masks[valid]
    if not len(masks):
        return valid, None
    scale_x, center_x = _crop_axis(masks.any(dim=1))
    scale_y, center_y = _crop_axis(masks.any(dim=2))
    zeros = torch.zeros_like(scale_x)
    theta = torch.stack((scale_x, zeros, center_x, zeros, scale_y, center_y), dim=-1).reshape(-1, 2, 3)
    with torch.autocast(device_type=images.device.type, enabled=False):
        grid = F.affine_grid(theta, (len(masks), images.size(1), 336, 336), align_corners=False)
        crops = F.grid_sample(images[valid].float(), grid, mode="bicubic",
                              padding_mode="border", align_corners=False)
    return valid, crops


def cosine_distance(student, teacher):
    return 1 - F.cosine_similarity(student.float(), teacher.float(), dim=-1)


def training_objective(model, backbone_owner, sample, settings, device):
    images = sample["image"].to(device, non_blocking=True)
    raw = sample["target_patch_raw"].to(device, non_blocking=True)
    targets = sample["target_patch_wise"].to(device, non_blocking=True)
    prompts = list(sample["prompt"])
    count = len(prompts)
    sources, donors = absent_pairs(sample["image_id"], prompts, settings.get("neg_ratio", 0))
    paired = torch.cat((images, images[sources])) if sources else images
    weights = {name: settings.get(f"{name}_weight", 0.) for name in ("bce", "dice", "vc", "vc_nce", "bg", "max_bce")}
    weights["neg"] = settings.get("neg_anchor_weight", weights["bg"])
    if settings.get("attn_route_weight", 0):
        weights["attn_route"] = float(settings.attn_route_weight)
    first_patch = backbone_owner.vision_model.trunk.num_prefix_tokens
    bf16 = settings.precision == "bf16"
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        if weights["vc"] or weights["vc_nce"]:
            valid, crops = virtual_crops(images, sample["target_pixel_wise"].to(device, non_blocking=True))
            crop_cls = backbone_owner.vision_model(crops, text=None)[:, 0].contiguous() if crops is not None else None
        else:
            valid, crop_cls = None, None
        if weights["bg"] or weights["vc_nce"] or (sources and weights["neg"]):
            base = backbone_owner.vision_model(images, text=None)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        features, logits, joint = model(paired, prompts + [prompts[index] for index in donors],
                                        return_training_outputs=True)
    losses = {name: logits.new_zeros(()) for name in weights}
    if "attn_route" in weights:
        attention = backbone_owner.vision_model.trunk.blocks[-1].attn.attn_map
        routing = attention[:count, :, 0, first_patch:].mean(dim=1, dtype=torch.float32)
        routing = routing / (routing.sum(dim=-1, keepdim=True) + 1e-6)
        losses["attn_route"] = -(targets * routing.clamp_min(1e-7).log()).sum(dim=-1).mean()
    log_probs = joint.log_softmax(dim=-1)
    positive_ce = -(targets * log_probs[:count, :raw.size(1)]).sum(dim=-1)
    if sources and joint.size(1) == raw.size(1):
        raise ValueError("Absent-pair supervision requires use_null_sink=true")
    neg_softce_weight = settings.get("neg_softce_weight", None)
    if sources and neg_softce_weight is not None:
        losses["softce"] = positive_ce.mean() + float(neg_softce_weight) * (-log_probs[count:, -1]).mean()
    else:
        losses["softce"] = torch.cat((positive_ce, -log_probs[count:, -1])).mean()
    if weights["bce"]:
        if sources and settings.get("balanced_neg", False):
            pos_bce = F.binary_cross_entropy_with_logits(logits[:count], raw)
            neg_bce = F.binary_cross_entropy_with_logits(logits[count:], torch.zeros_like(logits[count:]))
            losses["bce"] = 0.5 * (pos_bce + neg_bce)
        else:
            all_masks = F.pad(raw, (0, 0, 0, len(sources)))
            losses["bce"] = F.binary_cross_entropy_with_logits(logits, all_masks)
    if weights["max_bce"] and sources:
        peak = logits.amax(dim=-1)
        pos_mb = F.binary_cross_entropy_with_logits(peak[:count], torch.ones_like(peak[:count]))
        neg_mb = F.binary_cross_entropy_with_logits(peak[count:], torch.zeros_like(peak[count:]))
        losses["max_bce"] = 0.5 * (pos_mb + neg_mb)
    if weights["dice"]:
        probs = logits[:count].sigmoid()
        overlap = (probs * raw).sum(dim=-1)
        losses["dice"] = (1 - (2 * overlap + 1e-6) / (probs.sum(dim=-1) + raw.sum(dim=-1) + 1e-6)).mean()
    if weights["vc"] and crop_cls is not None:
        losses["vc"] = cosine_distance(features[:count, 0][valid], crop_cls).mean()
    if weights["vc_nce"] and crop_cls is not None and len(crop_cls) >= 2:
        tau = float(settings.get("vc_nce_temp", 0.07))
        z_s = F.normalize(features[:count, 0][valid].float(), dim=-1)
        z_c = F.normalize(crop_cls.float(), dim=-1)
        labels = torch.arange(len(z_s), device=z_s.device)
        sim_sc = (z_s @ z_c.T) / tau
        # Append unsteered base CLS as an explicit per-sample hard negative when target covers <50% area
        z_b = F.normalize(base[:count, 0][valid].float(), dim=-1)
        small = (raw[valid].mean(dim=-1) < 0.5).float()
        hard_neg = ((z_s * z_b).sum(dim=-1, keepdim=True) / tau) * small.unsqueeze(-1) + (-1e4) * (1.0 - small.unsqueeze(-1))
        loss_s2c = F.cross_entropy(torch.cat((sim_sc, hard_neg), dim=-1), labels)
        loss_c2s = F.cross_entropy(sim_sc.T, labels)
        losses["vc_nce"] = 0.5 * (loss_s2c + loss_c2s)
    if weights["bg"]:
        distance = cosine_distance(features[:count, first_patch:], base[:, first_patch:])
        background = 1 - raw
        losses["bg"] = ((distance * background).sum(dim=-1) / (background.sum(dim=-1) + 1e-6)).mean()
    if weights["neg"] and sources:
        distance = cosine_distance(features[count:], base[sources])
        losses["neg"] = 0.5 * (distance[:, 0].mean() + distance[:, first_patch:].mean())
    total = losses["softce"] + sum(weights[name] * losses[name] for name in weights)
    return total, losses, len(sources)
