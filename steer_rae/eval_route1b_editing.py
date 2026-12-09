"""Run authentic-CFG masked FlowEdit in Scale-RAE with frozen Route 3 masks."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from PIL import Image
import torch

from eval_route3_and_core import ROOT, SIGNALS, contour, load_mask, manifest, offline, patch_gt, patch_iou, summarize, write_json
from probe_rae_killswitches import pil, psnr, sheet
from probe_scale_killswitches import roi_metrics


def resolve_methods(requested, arms):
    defaults = [f"{arm}:{signal}" for arm in arms for signal in ("disp_best", "seg_head")]
    methods = requested if requested is not None else ["recon", "unmasked", *defaults, "gt_oracle"]
    if len(set(methods)) != len(methods):
        raise ValueError("Duplicate editing methods")
    resolved = {}
    for method in methods:
        if method in ("recon", "unmasked", "gt_oracle"):
            resolved[method] = method
            continue
        arm, sep, signal = method.partition(":")
        if not sep or arm not in arms or signal not in (*SIGNALS, "disp_best"):
            raise ValueError(f"Unknown editing method {method!r}")
        if signal == "disp_best":
            calibration = arms[arm]["calibration"]
            signal = max(("disp_raw", "disp_rel"), key=lambda key: calibration[key]["best_patch_iou"])
        resolved[method] = f"{arm}:{signal}"
    return resolved


def solver_grid(probe, steps):
    from scale_rae.model.diffusion_loss.diffusion.respace import space_timesteps

    if steps == len(probe.times) - 1:
        return probe.times
    native = probe.flow.sampler_timesteps
    indices = sorted(space_timesteps(len(native), [steps]), reverse=True) if steps > 1 else [len(native) - 1]
    return [native[index] for index in indices] + [0.0]


def flowedit(probe, source, masks, conditions, times, seed, source_cfg, target_cfg):
    from probe_1b_cfg_flowedit import guided
    from probe_scale_killswitches import monotone

    source_condition, target_condition = conditions
    generator = torch.Generator(device=source.device).manual_seed(seed)

    def velocity(delta, time):
        current = time[0]
        noise = torch.randn(source.shape, generator=generator, device=source.device, dtype=source.dtype)
        anchor = (1 - current) * source + current * noise
        source_v = guided(probe, anchor, time[:1], source_condition, source_cfg, use_interval=True)
        target_v = guided(probe, anchor + delta, time, target_condition, target_cfg, use_interval=True)
        return target_v - source_v

    zero = torch.zeros_like(source).expand(len(masks), -1, -1, -1)
    return source + monotone(velocity, times, zero, zero, masks)


def method_masks(resolved, arms, key, gt):
    masks = {}
    for name, method in resolved.items():
        if method in ("recon", "unmasked", "gt_oracle"):
            masks[name] = {"recon": torch.zeros_like(gt), "unmasked": torch.ones_like(gt), "gt_oracle": gt}[method]
        else:
            arm, signal = method.split(":")
            mask = arms[arm]["samples"][key][f"{signal}_mask"]
            if mask.shape != (16, 16) or mask.dtype != torch.bool:
                raise ValueError(f"Invalid exported mask for {key}/{method}")
            masks[name] = mask[None, None].to(gt.device)
    return masks


def edit_metrics(output, source, recon, gt, distractor, lpips):
    metrics = roi_metrics(output, source, recon, gt, lpips)
    if distractor is not None and distractor.any():
        mse = ((output - recon).square().mean(1, keepdim=True) * distractor).sum().div(distractor.sum()).item()
        metrics.update(distractor_psnr_vs_recon=psnr(mse), distractor_lpips_vs_recon=lpips(output, recon, distractor))
    return metrics


@torch.inference_mode()
def run_shard(args, rows, metadata, arms):
    from huggingface_hub import snapshot_download
    from probe_1b_cfg_flowedit import clip_metrics, verify_guidance
    from probe_scale_killswitches import ScaleProbe
    from transformers import CLIPModel, CLIPProcessor

    probe = ScaleProbe()
    clip_id = "openai/clip-vit-large-patch14"
    snapshot = snapshot_download(clip_id, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(snapshot, local_files_only=True)
    clip = CLIPModel.from_pretrained(snapshot, local_files_only=True).cuda().eval()
    resolved = metadata["methods"]
    times = solver_grid(probe, args.steps)
    results, verification = {}, None
    for index in range(args.shard_idx, len(rows), args.num_shards):
        row = rows[index]
        key, seed = row["id"], 1100 + index
        directory = args.out_dir / "images" / key
        directory.mkdir(parents=True, exist_ok=True)
        source, native, recon = probe.native({"path": row["image_path"]})
        tokens = native.transpose(1, 2).reshape(1, 1152, 16, 16).float()
        gt = load_mask(row["target_mask"], tokens.device)
        if not gt.any() or gt.all():
            raise ValueError(f"GT mask must contain both foreground and background for {key}")
        distractor = load_mask(row["distractor_mask"], tokens.device) if row.get("distractor_mask") else None
        truth = patch_gt(gt)
        masks = method_masks(resolved, arms, key, truth)
        captions = [row["source_prompt"], row["target_prompt"]]
        active = [name for name, mask in masks.items() if mask.any()]
        rgbs = dict.fromkeys(masks, recon)
        if verification is None or active:
            conditions = [probe.condition(f"Can you generate a photo of {caption}?") for caption in captions]
            if verification is None:
                verification = verify_guidance(probe, tokens, conditions[1])
                if not verification["unconditional_embedding_expand_exact"] or verification["explicit_cfg_formula_max_abs"] != 0 or not verification["effective_guided_vs_conditional_rms"] > 0:
                    raise RuntimeError("Authentic CFG verification failed")
            if active:
                mask_batch = torch.cat([masks[name] for name in active])
                states = flowedit(probe, tokens, mask_batch, conditions, times, seed, args.source_cfg, args.target_cfg)
                if not states.isfinite().all() or not torch.equal(torch.where(mask_batch, tokens, states), tokens.expand_as(states)):
                    raise RuntimeError(f"Non-finite or unanchored FlowEdit latents for {key}")
                rgbs.update({name: probe.decode(state) for name, state in zip(active, states.split(1), strict=True)})
        source_img, recon_img = pil(source), pil(recon)
        images = [source_img, recon_img, *[pil(rgb) for rgb in rgbs.values()]]
        box = Image.fromarray(gt[0, 0].bool().cpu().numpy()).getbbox()
        clip_scores = clip_metrics(clip, processor, images, box, captions)
        source_img.save(directory / "source.png")
        recon_img.save(directory / "recon.png")
        contour(source_img, truth[0, 0].cpu(), "#39f080").save(directory / "gt_overlay.png")
        metrics = {}
        for position, (name, rgb) in enumerate(rgbs.items()):
            mask, pic = masks[name], images[position + 2]
            file = directory / f"method_{position:02d}.png"
            pic.save(file)
            contour(pic, mask[0, 0].cpu(), "#fd487c").save(directory / f"overlay_{position:02d}.png")
            values = clip_scores[position + 2]
            values["margin_gain_over_recon"] = values.pop("target_minus_source_margin_gain_over_recon")
            metrics[name] = dict(edit_metrics(rgb, source, recon, gt, distractor, probe.lpips), **values,
                                 mask_iou_vs_gt=patch_iou(mask, truth).item(), mask_area_frac=mask.float().mean().item(),
                                 empty_mask=not mask.any().item())
        results[key] = dict(seed=seed, metrics=metrics)
        print(f"Completed {index + 1}/{len(rows)} ({key})", flush=True)
    return dict(config=metadata, guidance_verification=verification, step_times=times, per_image=results)


def shard_path(args, index):
    return args.out_dir / f"shard_{index:03d}_of_{args.num_shards:03d}.json"


def merge(args, rows, manifest_hash, mask_hash):
    merged, configs, times, verification = {}, [], [], []
    for index in range(args.num_shards):
        shard = json.loads(shard_path(args, index).read_text())
        config = shard["config"]
        expected_ids = {row["id"] for row in rows[index::args.num_shards]}
        if set(shard["per_image"]) != expected_ids or config["manifest_sha256"] != manifest_hash or (mask_hash and config["masks_sha256"] != mask_hash):
            raise ValueError(f"Shard {index} does not match the manifest or mask file")
        configs.append(config)
        times.append(shard["step_times"])
        verification.append(shard["guidance_verification"])
        merged.update(shard["per_image"])
    if any(config != configs[0] for config in configs) or any(grid != times[0] for grid in times):
        raise ValueError("Inconsistent settings across editing shards")
    methods = list(configs[0]["methods"])
    stats = {method: summarize([result["metrics"][method] for result in merged.values()]) for method in methods}
    per_image = {row["id"]: merged[row["id"]] for row in rows}
    displayed = [(i, method) for i, method in enumerate(methods) if method != "recon"]
    headers = ["Source", "Native recon", "GT contour", *[method for _, method in displayed]]
    for start in range(0, len(rows), 8):
        panels = []
        for row in rows[start:start + 8]:
            directory = args.out_dir / "images" / row["id"]
            files = ["source.png", "recon.png", "gt_overlay.png", *[f"overlay_{index:02d}.png" for index, _ in displayed]]
            pictures = []
            for name in files:
                with Image.open(directory / name) as image:
                    pictures.append(image.convert("RGB"))
            panels.append((f"{row['id']} | {row['referring_prompt']} | {row['source_prompt']} → {row['target_prompt']}", pictures))
        sheet(args.out_dir.resolve() / f"contact_{start // 8 + 1:02d}.png", headers, panels, side=200)
    write_json(args.out_dir / "summary.json", dict(config=configs[0], step_times=times[0],
               guidance_verification=verification, n=len(rows), means=stats, per_image=per_image))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--masks-pt", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--source-cfg", type=float, default=1.5)
    parser.add_argument("--target-cfg", type=float, default=4.5)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true", help="Merge completed shards and render contact sheets on CPU")
    args = parser.parse_args()
    if not 0 <= args.shard_idx < args.num_shards or not 1 <= args.steps <= 1000:
        parser.error("Require 0 <= shard-idx < num-shards and 1 <= steps <= 1000")
    if not all(math.isfinite(scale) for scale in (args.source_cfg, args.target_cfg)):
        parser.error("CFG scales must be finite")
    offline()
    rows, digest = manifest(args.manifest)
    if any(not re.fullmatch(r"[\w-]+", row["id"]) for row in rows) or args.num_shards > len(rows):
        parser.error("Use file-safe manifest IDs and at most one shard per scene")
    mask_hash = sha256(args.masks_pt.read_bytes()).hexdigest() if args.masks_pt else None
    if not args.merge_only:
        payload = torch.load(args.masks_pt, map_location="cpu", weights_only=True) if args.masks_pt else dict(arms={})
        arms = payload["arms"]
        ids = {row["id"] for row in rows}
        if args.masks_pt and (payload["manifest_sha256"] != digest or any(set(arm["samples"]) != ids for arm in arms.values())):
            parser.error("Exported masks do not match the manifest")
        metadata = dict(manifest_sha256=digest, masks_sha256=mask_hash, methods=resolve_methods(args.methods, arms),
                        steps=args.steps, target_cfg=args.target_cfg, source_cfg=args.source_cfg)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(shard_path(args, args.shard_idx), run_shard(args, rows, metadata, arms))
    if args.merge_only or args.num_shards == 1:
        merge(args, rows, digest, mask_hash)


if __name__ == "__main__":
    main()
