"""Evaluate SO400M CORE and Route 3, then export calibration-only masks for Route 1B."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "SteerViT/src")]
from probe_rae_killswitches import pil, psnr, sheet
from probe_scale_killswitches import roi_metrics

GATES = (0.0, 0.25, 0.5, 1.0, 1.5)
SIGNALS = ("disp_raw", "disp_rel", "seg_head")
MAP_KEYS = dict(zip(SIGNALS, ("disp_raw", "disp_rel", "seg_prob")))


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HOME=str(ROOT / "hf_cache"), HF_DATASETS_CACHE=str(ROOT / "hf_cache/datasets"),
                      TRANSFORMERS_CACHE=str(ROOT / "hf_cache/hub"), HF_HUB_CACHE=str(ROOT / "hf_cache/hub"))


def manifest(path):
    content = path.read_bytes()
    rows = json.loads(content)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty manifest or duplicate IDs in {path}")
    return rows, sha256(content).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize(rows):
    result = {}
    for key in sorted({key for row in rows for key in row}):
        values = [row[key] for row in rows if row.get(key) is not None]
        finite = [value for value in values if value != "infinite"]
        result[key] = "infinite" if len(finite) < len(values) else (float(np.mean(finite)) if finite else None)
        if len(finite) < len(values):
            result[f"{key}_infinite_count"] = len(values) - len(finite)
            result[f"{key}_finite_mean"] = float(np.mean(finite)) if finite else None
    return result


def load_mask(path, device):
    with Image.open(ROOT / path) as image:
        mask = image.convert("L").resize((224, 224), Image.Resampling.NEAREST)
    return (to_tensor(mask)[None] > 0.5).float().to(device)


def patch_gt(mask):
    return F.avg_pool2d(mask, 14) >= 0.5


def patch_iou(predicted, truth):
    intersection = (predicted & truth).flatten(1).sum(1)
    union = (predicted | truth).flatten(1).sum(1)
    return torch.where(union > 0, intersection / union, 1.0)


def fit_threshold(scores, truth):
    values = scores.numpy().reshape(len(scores), -1)
    labels = truth.numpy().reshape(values.shape).astype(np.int64)
    lo, hi = float(values.min()), float(values.max())
    grid = np.unique(np.r_[np.linspace(lo, hi, 1025), np.quantile(values, np.linspace(0, 1, 1025)),
                           np.nextafter(np.float32(hi), np.float32(np.inf))].astype(np.float32))
    ious = np.zeros(len(grid))
    for row, gt in zip(values, labels):
        order = np.argsort(row)
        start = np.searchsorted(row[order], grid)
        tp = gt.sum() - np.r_[0, gt[order].cumsum()][start]
        union = gt.sum() + row.size - start - tp
        ious += np.divide(tp, union, out=np.ones(len(grid)), where=union > 0)
    best = np.flatnonzero(ious == ious.max())[-1]
    return float(grid[best])


def localization(maps, truth, calibrated=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    result = {}
    truth = torch.stack(truth).bool()
    for name, key in MAP_KEYS.items():
        scores = torch.stack([item[key] for item in maps]).float()
        if not scores.isfinite().all():
            raise ValueError(f"Non-finite scores for {name}")
        tau = fit_threshold(scores, truth) if calibrated is None else calibrated[name]["threshold"]
        predictions = scores >= tau
        labels = truth.numpy().ravel()
        metrics = dict(threshold=tau, auroc=float(roc_auc_score(labels, scores.numpy().ravel())) if labels.any() and (~labels).any() else None,
                       ap=float(average_precision_score(labels, scores.numpy().ravel())) if labels.any() else None)
        metrics["best_patch_iou" if calibrated is None else "calibrated_patch_iou"] = patch_iou(predictions, truth).mean().item()
        result[name] = metrics
        for item, prediction in zip(maps, predictions):
            item[f"{name}_mask"] = prediction
    return result


def decoded_metrics(output, source, recon, fg, lpips):
    result = roi_metrics(output, source, recon, fg, lpips)
    result.update(fg_lpips_vs_recon=lpips(output, recon, fg), full_psnr_vs_recon=psnr((output - recon).square().mean().item()))
    return result


def native_metrics(decoder, lpips, tokens, zero, source, recon, fg, occupancy, gate):
    drift = (tokens - zero).square().mean(-1)
    l2 = (tokens - zero).norm(dim=-1)
    cosine = F.cosine_similarity(tokens, zero, dim=-1)
    output = recon if gate == 0 else decode(decoder, tokens)
    stats = decoded_metrics(output, source, recon, fg, lpips)
    for name, region in (("bg", occupancy == 0), ("fg", occupancy == 1)):
        for key, values in ((f"E_{name}", drift), (f"{name}_drift_l2", l2), (f"{name}_cos", cosine)):
            stats[key] = values[region].mean().item() if region.any() else None
    stats["fg_bg_ratio"] = stats["E_fg"] / stats["E_bg"] if stats["E_bg"] and stats["E_fg"] is not None else None
    if gate == 1.0:
        for name, restore in (("bg", occupancy == 0), ("fg", occupancy == 1)):
            swapped = decode(decoder, torch.where(restore[..., None], zero, tokens))
            stats[f"bg_mse_swap_{name}"] = ((swapped - recon).square().mean(1, keepdim=True) * (1 - fg)).sum().div((1 - fg).sum()).item()
            error = stats["bg_mse_vs_recon"]
            stats[f"bg_mse_rescue_by_{name}_pct"] = 100 * (1 - stats[f"bg_mse_swap_{name}"] / error) if error else None
    return stats, output


def decode(decoder, tokens):
    prefix = tokens.new_zeros((tokens.shape[0], 1, tokens.shape[-1]))
    logits = decoder(torch.cat((prefix, tokens), dim=1), drop_cls_token=True).logits
    return (decoder.unpatchify(logits) * 0.5 + 0.5).clamp(0, 1)


def evaluate_maps(model, rows, *, decoder=None, lpips=None, gallery_ids=()):
    maps, labels, stats, pictures = {}, [], {}, {}
    transform = model.get_transforms()
    for row in rows:
        key = row["id"]
        with Image.open(ROOT / row["image_path"]) as image:
            pixels = transform(image.convert("RGB"))[None].cuda()
        fg = load_mask(row["target_mask"], pixels.device)
        labels.append(patch_gt(fg).reshape(16, 16).cpu())
        text = [row["referring_prompt"]]
        zero = model(pixels, gate_factor=0.0)
        logits, tokens = model(pixels, text, gate_factor=1.0, return_segmentation_logits=True, return_features=True)
        raw = (tokens - zero).square().mean(-1).reshape(16, 16)
        maps[key] = dict(disp_raw=raw.cpu(), disp_rel=((raw - raw.min()) / (raw.max() - raw.min() + 1e-8)).cpu(),
                         seg_prob=logits.sigmoid().reshape(16, 16).cpu())
        if decoder is not None:
            source, recon = (pixels + 1) * 0.5, decode(decoder, zero)
            occupancy = F.avg_pool2d(fg, 14).flatten(1)
            stats[key] = {}
            for gate in GATES:
                state = {0.0: zero, 1.0: tokens}.get(gate)
                if state is None:
                    state = model(pixels, text, gate_factor=gate)
                stats[key][str(gate)], output = native_metrics(decoder, lpips, state, zero, source, recon, fg, occupancy, gate)
                if gate == 1.0 and key in gallery_ids:
                    pictures[key] = (pil(source), pil(recon), pil(output))
    return maps, labels, stats, pictures


def contour(image, mask, color):
    region = Image.fromarray(mask.numpy()).convert("L").resize(image.size, Image.Resampling.NEAREST)
    boundary = np.asarray(region) != np.asarray(region.filter(ImageFilter.MinFilter(3)))
    return Image.composite(Image.new("RGB", image.size, color), image, Image.fromarray(boundary).convert("L"))


def run_core(suite, model, args, name, pooling="mean"):
    class CoreArm:
        get_transforms = model.get_transforms

        def get_global_features(self, images, texts):
            if name == "unsteered":
                return model.get_global_features(images, texts, gate_factor=0.0)
            if pooling == "mean":
                return model.get_global_features(images, texts, gate_factor=1.0)
            zero = model(images, gate_factor=0.0)
            logits, tokens = model(images, texts, gate_factor=1.0,
                                   return_segmentation_logits=True, return_features=True)
            if pooling.startswith("disp_"):
                weights = (tokens - zero).square().mean(-1)
                weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            elif pooling.startswith("head_"):
                weights = logits.softmax(dim=-1)
            else:
                raise ValueError(f"Unknown CORE pooling: {pooling}")
            source = zero if pooling.endswith("_z0") else tokens
            return (weights.unsqueeze(-1) * source).sum(dim=1)

    tag = name if pooling == "mean" else f"{name}:{pooling}"
    return suite.run_core(CoreArm(), SimpleNamespace(model=tag, scene=None, verify_reference=False,
                                                    num_workers=args.num_workers, batch_size=args.batch_size, device="cuda"))


def image_keys(rows):
    return ({int(row["coco_image_id"]) for row in rows if "coco_image_id" in row},
            {(ROOT / row["image_path"]).resolve() for row in rows})


@torch.inference_mode()
def run(args):
    from matplotlib import colormaps
    import eval_repro_suite as suite
    from probe_scale_killswitches import Perceptual
    from steer_rae.model import SteerSigLIP2SO400M
    from steer_rae.verify_identity import load_decoder

    arms = dict(item.split("=", 1) for item in args.arms)
    if len(arms) != len(args.arms) or any(not name or ":" in name or name == "unsteered" for name in arms):
        raise ValueError("Use distinct NAME=CHECKPOINT arms, reserving unsteered for the baseline")
    calib, calib_hash = manifest(args.calib_manifest)
    ids, sources = image_keys(calib)
    if len(ids) != len(calib) or len(sources) != len(calib):
        raise ValueError("Calibration requires unique COCO images")
    exports = {}
    for path in args.export_manifests:
        rows, digest = manifest(path)
        other_ids, other_sources = image_keys(rows)
        if ids & other_ids or sources & other_sources or path.stem in exports:
            raise ValueError(f"Duplicate export stem or overlapping images in {path}")
        exports[path.stem] = (rows, dict(manifest_sha256=digest, calibration_manifest_sha256=calib_hash, arms={}))
        ids.update(other_ids)
        sources.update(other_sources)
    diverse = sorted(calib, key=lambda row: (row.get("dataset", ""), row.get("target_area", 0)))
    chosen = [diverse[idx] for idx in np.linspace(0, len(diverse) - 1, min(8, len(diverse)), dtype=int)]
    gallery = {row["id"]: [] for row in chosen}
    headers = ["Source", "Native recon"]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    decoder, lpips = load_decoder(), Perceptual()
    core, route3, heldout, model = {}, {}, {name: {} for name in exports}, None
    for name, checkpoint in arms.items():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if model is None or model.token_gate != state["token_gate"]:
            del model
            model = SteerSigLIP2SO400M(token_gate=state["token_gate"]).cuda().eval()
        model.load_trainable_state_dict(state["state_dict"])
        del state
        if "unsteered" not in core:
            core["unsteered"] = run_core(suite, model, args, "unsteered")
        for pooling in args.core_poolings:
            key = name if pooling == "mean" else f"{name}:{pooling}"
            core[key] = run_core(suite, model, args, name, pooling=pooling)
        maps, truth, stats, pictures = evaluate_maps(model, calib, decoder=decoder, lpips=lpips, gallery_ids=gallery)
        thresholds = localization(list(maps.values()), truth)
        means = {str(gate): summarize([row[str(gate)] for row in stats.values()]) for gate in GATES}
        rescue = means["1.0"]
        error = rescue["bg_mse_vs_recon"]
        route3[name] = dict(gates=means, per_image=stats, calibration=thresholds,
                            **{f"bg_mse_rescue_by_{side}_pct": 100 * (1 - rescue[f"bg_mse_swap_{side}"] / error) if error else None for side in ("bg", "fg")})
        headers.extend(f"{name} {label}" for label in ("gate 1", "drift", "raw", "relative", "head"))
        truth_by_id = dict(zip(maps, truth))
        for key, panels in gallery.items():
            source, recon, edited = pictures[key]
            if not panels:
                panels.extend((source, recon))
            heat = Image.fromarray(colormaps["magma"](maps[key]["disp_rel"].numpy(), bytes=True)[..., :3]).resize(edited.size, Image.Resampling.NEAREST)
            panels.extend((edited, heat, *(contour(contour(edited, truth_by_id[key], "#39f080"), maps[key][f"{signal}_mask"], "#fd487c") for signal in SIGNALS)))
        for stem, (rows, payload) in exports.items():
            maps, truth, _, _ = evaluate_maps(model, rows)
            heldout[stem][name] = localization(list(maps.values()), truth, thresholds)
            payload["arms"][name] = dict(calibration=thresholds, samples=maps)
    baseline = next(iter(route3.values()))
    route3["unsteered"] = dict(gates={"0.0": baseline["gates"]["0.0"]},
                               per_image={key: {"0.0": gates["0.0"]} for key, gates in baseline["per_image"].items()})
    write_json(out / "core.json", core)
    write_json(out / "route3_native.json", dict(calibration_manifest_sha256=calib_hash, arms=route3,
               feature_and_swap_patches="pure foreground/background; mixed patches stay steered in swaps",
               localization="pooled patch AUROC/AP; macro patch IoU at >=50% GT patch occupancy",
               rescue="100 * (1 - mean swapped BG MSE / mean gate-1 BG MSE)"))
    sheet(out.resolve() / "route3_native_gallery.png", headers,
          [(f"{row['id']} | {row['referring_prompt']} | GT green, prediction pink", gallery[row["id"]]) for row in chosen])
    for stem, (_, payload) in exports.items():
        torch.save(payload, out / f"masks_{stem}.pt")
        write_json(out / f"masks_{stem}_metrics.json", heldout[stem])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--calib-manifest", type=Path, required=True)
    parser.add_argument("--export-manifests", type=Path, nargs="*", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32, help="CORE image batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="CORE DataLoader workers")
    parser.add_argument("--core-poolings", nargs="+", default=["mean", "disp_z1", "disp_z0", "head_z1", "head_z0"],
                        choices=["mean", "disp_z1", "disp_z0", "head_z1", "head_z0"])
    args = parser.parse_args()
    offline()
    run(args)


if __name__ == "__main__":
    main()
