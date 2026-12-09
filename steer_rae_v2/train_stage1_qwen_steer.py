"""Train Stage 1 Qwen steering on COCO and Visual Genome with torchrun."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from steervit import train_utils
from steervit.train_data import ReferentialSegmentationDataset

from .qwen_steer import QWEN_ID, QWEN_REVISION, VISION_ID, QwenSteerSigLIP2, _snapshot


class SoftCrossEntropyLoss(nn.Module):
    def forward(self, logits, targets):
        return -(targets * logits.log_softmax(dim=-1)).sum(dim=-1)


def validation_augment(image, mask, _prompt):
    size = QwenSteerSigLIP2.image_size
    image = image.resize(size, Image.Resampling.BILINEAR)
    mask = mask.resize(size, Image.Resampling.NEAREST)
    return image, torch.from_numpy(np.array(mask, dtype=bool))


def make_loaders(config, data_config, rank, world_size):
    datasets = {
        name: ReferentialSegmentationDataset(
            data_config, split, transforms=QwenSteerSigLIP2.get_transforms(),
            img_res=QwenSteerSigLIP2.image_size[0], patch_size=QwenSteerSigLIP2.patch_size,
            allowed_datasets=list(config.data.allowed_datasets),
        )
        for name, split in (("train", "train"), ("val", "validation"))
    }
    datasets["val"].joint_augment = validation_augment
    return train_utils.get_dataloaders(datasets, rank, world_size, config)


def region_mean(values, mask):
    count = mask.sum(dim=-1)
    return values.masked_fill(~mask, 0).sum(dim=-1) / count.clamp_min(1)


def batch_terms(model, batch, criterion, device, bf16):
    images = batch["image"].to(device, non_blocking=True)
    targets = batch["target_patch_wise"].to(device, non_blocking=True).float()
    pixels = batch["target_pixel_wise"].to(device, non_blocking=True)
    patch = QwenSteerSigLIP2.patch_size
    occupancy = F.avg_pool2d(pixels[:, None].float(), patch, stride=patch).flatten(1)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        outputs = model(images, batch["prompt"], return_dict=True)
    logits = outputs["seg_logits"].float()
    seg = criterion(logits, targets)
    bg, fg = occupancy == 0, occupancy == 1
    bg_valid = bg.any(dim=-1) & (occupancy > 0).any(dim=-1)
    fg_valid = fg.any(dim=-1)
    squared = (outputs["z1"].float() - outputs["z0"].float()).square()
    anchor = region_mean(squared.mean(dim=-1), bg)
    with torch.no_grad():
        drift = squared.sum(dim=-1).sqrt()
        bg_drift, fg_drift = region_mean(drift, bg), region_mean(drift, fg)
    return seg, logits, targets, anchor, bg_drift, fg_drift, bg_valid, fg_valid


def reduce_sum(value):
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def train_step(model, batch, criterion, optimizer, config, device, world_size, parameters):
    optimizer.zero_grad(set_to_none=True)
    seg, _, _, anchor, bg_drift, fg_drift, bg_valid, fg_valid = batch_terms(
        model, batch, criterion, device, config.precision == "bf16",
    )
    anchor_sum = anchor.masked_fill(~bg_valid, 0).sum()
    totals = reduce_sum(torch.stack([
        seg.detach().sum(), anchor_sum.detach(), (bg_drift * bg_valid).sum(),
        (fg_drift * fg_valid).sum(), bg_valid.sum(), fg_valid.sum(),
    ]))
    seg_sum, bg_sum, bg_l2, fg_l2, bg_count, fg_count = totals
    bg_count, fg_count = bg_count.clamp_min(1), fg_count.clamp_min(1)
    # DDP averages gradients across ranks, so scale each local anchor sum by world size.
    loss = seg.mean() + config.bg_anchor_weight * world_size * anchor_sum / bg_count
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(
        parameters, config.max_grad_norm, error_if_nonfinite=True,
    )
    optimizer.step()
    seg_loss = seg_sum / (seg.numel() * world_size)
    bg_loss = bg_sum / bg_count
    return {
        "trainer/loss": seg_loss + config.bg_anchor_weight * bg_loss,
        "trainer/seg_loss": seg_loss,
        "trainer/bg_loss": bg_loss,
        "trainer/bg_drift_l2": bg_l2 / bg_count,
        "trainer/fg_drift_l2": fg_l2 / fg_count,
        "trainer/grad_norm": grad_norm,
    }


@torch.no_grad()
def validate(model, loader, criterion, device, bf16, world_size):
    model.eval()
    stats = defaultdict(lambda: [0.0, 0.0, 0])
    regions = torch.zeros(4, device=device, dtype=torch.float64)
    for batch in loader:
        seg, logits, targets, _, bg_drift, fg_drift, bg_valid, fg_valid = batch_terms(
            model, batch, criterion, device, bf16,
        )
        pmass = (logits.softmax(dim=-1) * (targets > 0)).sum(dim=-1)
        for dataset, loss, mass in zip(batch["dataset"], seg.tolist(), pmass.tolist()):
            for name in ("AVG", dataset):
                row = stats[name]
                row[0] += loss
                row[1] += mass
                row[2] += 1
        regions += torch.stack([
            (bg_drift * bg_valid).sum(), (fg_drift * fg_valid).sum(),
            bg_valid.sum(), fg_valid.sum(),
        ])

    gathered = [dict(stats)]
    if dist.is_initialized():
        gathered = [None] * world_size
        dist.all_gather_object(gathered, dict(stats))
    stats.clear()
    for shard in gathered:
        for name, values in shard.items():
            stats[name] = [a + b for a, b in zip(stats[name], values)]
    bg_sum, fg_sum, bg_count, fg_count = reduce_sum(regions).tolist()
    metrics = {
        "bg_drift/val/AVG": bg_sum / max(bg_count, 1),
        "fg_drift/val/AVG": fg_sum / max(fg_count, 1),
    }
    for name, (loss, mass, count) in sorted(stats.items()):
        metrics[f"loss/val/{name}"] = loss / count
        metrics[f"pmass/val/{name}"] = mass / count
    model.train()
    return metrics


def save_checkpoint(path, model, optimizer, scheduler, step, layout, best_pmass):
    checkpoint = {
        "state_dict": {name: value.cpu() for name, value in model.trainable_state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "layout": layout,
        "token_gate": model.token_gate,
        "text_layer": model.text_layer,
        "best_pmass": best_pmass,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def restore_checkpoint(path, model, optimizer, scheduler, layout):
    if path is None:
        return 0, -1.0
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["layout"] != layout or checkpoint["token_gate"] != model.token_gate
            or checkpoint["text_layer"] != model.text_layer):
        raise ValueError("Checkpoint data, training layout, or model settings differ from this run.")
    model.load_trainable_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint["step"], checkpoint["best_pmass"]


def train(args, config, data_config, rank, world_size, device):
    settings = config.train
    output_dir = Path(config.eval.output_dir)
    train_utils.seed_everything(config.seed)
    bf16 = settings.precision == "bf16"
    raw_model = QwenSteerSigLIP2(
        token_gate=config.token_gate, shared_root=args.shared_root,
        frozen_dtype=torch.bfloat16 if bf16 else torch.float32,
        attn_implementation="sdpa" if bf16 else "eager", text_layer=config.get("text_layer", -1),
    ).to(device)
    parameters = [p for p in raw_model.parameters() if p.requires_grad]
    connector = list(raw_model.connector.parameters())
    connector_ids = {id(p) for p in connector}
    optimizer = torch.optim.AdamW([
        {"params": connector, "weight_decay": 0.01},
        {"params": [p for p in parameters if id(p) not in connector_ids], "weight_decay": 0.1},
    ], lr=settings.initial_lr, fused=device.type == "cuda")

    def lr_factor(step):
        progress = min(step / settings.cos_decay_steps, 1.0)
        floor = settings.final_lr / settings.initial_lr
        return floor + (1 - floor) * (0.5 + 0.5 * math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    loaders = make_loaders(config, data_config, rank, world_size)
    loader = loaders["train"]
    batches_per_epoch = len(loader)
    if not batches_per_epoch:
        raise ValueError("The training split cannot fill one batch per rank.")
    layout = {
        "seed": config.seed, "world_size": world_size, "batches_per_epoch": batches_per_epoch,
        "data": OmegaConf.to_container(data_config, resolve=True),
        "allowed_datasets": list(config.data.allowed_datasets),
        **{key: settings[key] for key in (
            "batch_size", "num_workers", "precision", "initial_lr", "final_lr", "cos_decay_steps",
            "max_grad_norm", "bg_anchor_weight",
        )},
    }
    step, best_pmass = restore_checkpoint(args.resume, raw_model, optimizer, scheduler, layout)
    model = raw_model
    if dist.is_initialized():
        model = DistributedDataParallel(raw_model, device_ids=[device.index], broadcast_buffers=False)
    model.train()
    epoch, consumed = divmod(step, batches_per_epoch)
    end = settings.train_iters
    criterion = SoftCrossEntropyLoss()
    with ExitStack() as stack:
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Trainable parameters: {sum(p.numel() for p in parameters):,}", flush=True)
            train_log = stack.enter_context((output_dir / "train_metrics.jsonl").open("a", buffering=1))
            val_log = stack.enter_context((output_dir / "val_metrics.jsonl").open("a", buffering=1))

        while step < end:
            seed = config.seed + epoch * world_size + rank
            train_utils.seed_everything(seed)
            loader.generator.manual_seed(seed)
            if loaders["train_sampler"] is not None:
                loaders["train_sampler"].set_epoch(epoch)
            for batch in islice(loader, consumed, None):
                lr = optimizer.param_groups[0]["lr"]
                metrics = train_step(model, batch, criterion, optimizer, settings,
                                     device, world_size, parameters)
                scheduler.step()
                step += 1
                if rank == 0 and (step == 1 or step % settings.log_every == 0 or step == end):
                    values = {"step": step, "trainer/lr": lr,
                              **{name: value.item() for name, value in metrics.items()}}
                    train_log.write(json.dumps(values, allow_nan=False) + "\n")
                val_interval = config.eval.every_n_steps
                evaluated = step == end or (val_interval and step % val_interval == 0)
                new_best = False
                if evaluated:
                    # The validation sampler has uneven rank lengths and the raw model has no collectives.
                    val_metrics = validate(raw_model, loaders["val"], criterion, device, bf16, world_size)
                    pmass = val_metrics["pmass/val/AVG"]
                    new_best = pmass > best_pmass
                    best_pmass = max(pmass, best_pmass)
                    if rank == 0:
                        val_log.write(json.dumps({"step": step, **val_metrics}, allow_nan=False) + "\n")
                        print(f"Step {step} validation pmass/AVG {pmass:.6f}", flush=True)
                checkpoint_interval = config.eval.get("checkpoint_every", val_interval)
                if rank == 0:
                    if new_best:
                        save_checkpoint(output_dir / "best.pt", raw_model, optimizer, scheduler,
                                        step, layout, best_pmass)
                    if evaluated or (checkpoint_interval and step % checkpoint_interval == 0):
                        save_checkpoint(output_dir / "last.pt", raw_model, optimizer, scheduler,
                                        step, layout, best_pmass)
                if step == end:
                    break
            epoch += 1
            consumed = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/steer_rae_v2_stage1_anchored.yaml")
    parser.add_argument("--data-config", default="configs/data_local.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--bg-anchor-weight", type=float)
    parser.add_argument("--token-gate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-steps", type=int, help="Final optimizer step, including restored steps")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve settings and check local model snapshots without loading weights or data")
    parser.add_argument("--resume", type=Path, help="Path to a Stage 1 training checkpoint")
    parser.add_argument("--shared-root", type=Path, help="Shared root containing hf_cache/hub")
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    data_config = OmegaConf.load(args.data_config)
    for key, value in (
        ("eval.output_dir", args.output_dir), ("train.bg_anchor_weight", args.bg_anchor_weight),
        ("token_gate", args.token_gate), ("train.train_iters", args.max_steps),
    ):
        if value is not None:
            OmegaConf.update(config, key, value)
    settings = config.train
    if settings.precision not in {"bf16", "fp32"} or not (
        math.isfinite(settings.bg_anchor_weight) and settings.bg_anchor_weight >= 0
    ):
        parser.error("Use bf16 or fp32 and a finite nonnegative background anchor weight.")
    if min(settings.num_workers, config.eval.every_n_steps, config.eval.get("checkpoint_every", 0)) < 0:
        parser.error("Worker counts and evaluation and checkpoint intervals must be nonnegative.")
    if min(settings.batch_size, settings.train_iters, settings.log_every, settings.cos_decay_steps) <= 0:
        parser.error("Batch size, training steps, logging and decay intervals must be positive.")
    if not (0 < settings.final_lr <= settings.initial_lr < math.inf
            and 0 < settings.max_grad_norm < math.inf):
        parser.error("Use finite positive learning rates and gradient norm, with final_lr <= initial_lr.")
    if args.resume is not None and not args.resume.is_file():
        parser.error(f"Checkpoint does not exist at {args.resume}")
    if args.dry_run:
        vision = _snapshot(VISION_ID, args.shared_root)
        text = _snapshot(QWEN_ID, args.shared_root, revision=QWEN_REVISION)
        if int(os.environ.get("RANK", 0)) == 0:
            print(OmegaConf.to_yaml(config, resolve=True), end="")
            print(f"Vision snapshot {vision}\nQwen snapshot {text}", flush=True)
        return
    if not torch.cuda.is_available():
        parser.error("Stage 1 training requires CUDA. Use --dry-run to check the configuration on CPU.")
    launched = "LOCAL_RANK" in os.environ
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if launched:
        dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank() if launched else 0
        world_size = dist.get_world_size() if launched else 1
        train(args, config, data_config, rank, world_size, device)
    finally:
        if launched:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
