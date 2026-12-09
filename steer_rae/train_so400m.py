"""Launch with torchrun --standalone --nproc-per-node=8 -m steer_rae.train_so400m."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from steervit import train_utils as utils
from steervit.train_data import ReferentialSegmentationDataset

from .model import SteerSigLIP2SO400M


class SoftCrossEntropyLoss(nn.Module):
    def forward(self, logits, targets):
        return -(targets * logits.log_softmax(dim=-1)).sum(dim=-1)


def validation_augment(image, mask, _prompt):
    size = SteerSigLIP2SO400M.image_size
    image = image.resize(size, Image.Resampling.BILINEAR)
    mask = mask.resize(size, Image.Resampling.NEAREST)
    return image, torch.from_numpy(np.array(mask, dtype=bool))


def make_loaders(config, data_config, rank, world_size):
    model = SteerSigLIP2SO400M
    datasets = {
        name: ReferentialSegmentationDataset(
            data_config, split, transforms=model.get_transforms(), img_res=model.image_size[0],
            patch_size=model.patch_size, allowed_datasets=list(config.data.allowed_datasets),
        )
        for name, split in (("train", "train"), ("val", "validation"))
    }
    datasets["val"].joint_augment = validation_augment
    return utils.get_dataloaders(datasets, rank, world_size, config)


def region_means(values, mask):
    count = mask.sum(dim=-1)
    return (values * mask).sum(dim=-1) / count.clamp_min(1), count > 0


def batch_terms(model, batch, criterion, device, bf16):
    images = batch["image"].to(device, non_blocking=True)
    targets = batch["target_patch_wise"].to(device, non_blocking=True).float()
    pixels = batch["target_pixel_wise"].to(device, non_blocking=True)
    patch = SteerSigLIP2SO400M.patch_size
    occupancy = F.avg_pool2d(pixels[:, None].float(), patch, stride=patch).flatten(1)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        # Keep the teacher pass in both arms so their training compute matches.
        with torch.no_grad():
            teacher = (model.module if isinstance(model, DistributedDataParallel) else model)(images)
        logits, student = model(
            images, batch["prompt"], return_segmentation_logits=True, return_features=True,
        )

    logits = logits.float()
    seg = criterion(logits, targets)
    bg = occupancy == 0
    fg = occupancy == 1
    present = (occupancy > 0).any(dim=-1)
    squared_l2 = (student.float() - teacher.detach().float()).square().sum(dim=-1)
    anchor, bg_valid = region_means(squared_l2 / student.shape[-1], bg)
    bg_valid = bg_valid & present
    with torch.no_grad():
        drift = squared_l2.sqrt()
        bg_drift, _ = region_means(drift, bg)
        fg_drift, fg_valid = region_means(drift, fg)
    return seg, logits, targets, anchor, bg_drift, fg_drift, bg_valid, fg_valid


def reduce_sum(value):
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def gradient_norms(named_parameters):
    groups = {"cross_attn": [], "attn_gate": [], "connector": [], "lin_seg_head": []}
    for name, parameter in named_parameters:
        if parameter.grad is None:
            continue
        group = next((part for part in name.split(".") if part in groups), None)
        if group is not None:
            groups[group].append(parameter.grad.detach().norm())
    return {
        f"trainer/{group}_grad_norm": torch.stack(norms).norm()
        for group, norms in groups.items()
    }


def train_step(model, raw_model, batch, criterion, optimizer, config, device, world_size):
    optimizer.zero_grad(set_to_none=True)
    seg, _, _, anchor, bg_drift, fg_drift, bg_valid, fg_valid = batch_terms(
        model, batch, criterion, device, config.precision == "bf16",
    )
    anchor_sum = (anchor * bg_valid).sum()
    totals = reduce_sum(torch.stack([
        seg.detach().sum(), anchor_sum.detach(), (bg_drift * bg_valid).sum(),
        (fg_drift * fg_valid).sum(), bg_valid.sum(), fg_valid.sum(),
    ]))
    seg_sum, bg_sum, bg_l2, fg_l2, bg_count, fg_count = totals
    # DDP averages gradients. Scale local sums to differentiate the global eligible-image mean.
    loss = seg.mean() + config.bg_anchor_weight * world_size * anchor_sum / bg_count.clamp_min(1)
    loss.backward()
    grad_parts = gradient_norms(raw_model.named_parameters())
    grad_norm = nn.utils.clip_grad_norm_(
        (p for p in raw_model.parameters() if p.requires_grad),
        config.max_grad_norm, error_if_nonfinite=True,
    )
    optimizer.step()
    seg_loss = seg_sum / (seg.shape[0] * world_size)
    bg_loss = bg_sum / bg_count.clamp_min(1)
    return {
        "trainer/loss": seg_loss + config.bg_anchor_weight * bg_loss,
        "trainer/seg_loss": seg_loss,
        "trainer/bg_loss": bg_loss,
        "trainer/bg_drift_l2": bg_l2 / bg_count.clamp_min(1),
        "trainer/fg_drift_l2": fg_l2 / fg_count.clamp_min(1),
        "trainer/head_weight_norm": raw_model.lin_seg_head.weight.detach().norm(),
        "trainer/grad_norm": grad_norm,
        **grad_parts,
    }


@torch.no_grad()
def validate(model, loader, criterion, device, bf16, world_size):
    model.eval()
    stats = defaultdict(lambda: [0.0, 0.0, 0])
    regions = torch.zeros(4, device=device)
    for batch in loader:
        seg, logits, target, _, bg_drift, fg_drift, bg_valid, fg_valid = batch_terms(
            model, batch, criterion, device, bf16,
        )
        pmass = (logits.softmax(dim=-1) * (target > 0)).sum(dim=-1)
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
    model.train()
    metrics = {
        "bg_drift/val/AVG": bg_sum / max(bg_count, 1),
        "fg_drift/val/AVG": fg_sum / max(fg_count, 1),
    }
    for name, (loss, mass, count) in sorted(stats.items()):
        metrics[f"loss/val/{name}"] = loss / count
        metrics[f"pmass/val/{name}"] = mass / count
    return metrics


def save_checkpoint(output_dir, model, optimizer, scheduler, step, layout, bg_weight, filename="last.pt"):
    checkpoint = {
        "state_dict": {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "layout": layout,
        "token_gate": model.token_gate,
        "bg_anchor_weight": bg_weight,
    }
    with tempfile.NamedTemporaryFile(dir=output_dir, prefix=f".{filename}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, output_dir / filename)
        finally:
            temporary.unlink(missing_ok=True)


def restore_checkpoint(args, model, optimizer, scheduler, layout, bg_weight, output_dir):
    path = args.resume or args.warm_start
    if path is None:
        return 0
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["layout"] != layout or checkpoint["token_gate"] != model.token_gate:
        raise ValueError("Checkpoint training layout, optimizer settings or model architecture differ.")
    if args.resume and checkpoint["bg_anchor_weight"] != bg_weight:
        raise ValueError("Use --warm-start to change the background anchor weight.")
    if args.warm_start and Path(path).resolve().parent == output_dir.resolve():
        raise ValueError("Set a separate --output-dir when branching with --warm-start.")
    model.load_trainable_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint["step"]


def report_benchmark(output_dir, start, device, steps, world_size, batch_size, bg_weight, rank):
    torch.cuda.synchronize()
    totals = torch.tensor(
        [time.perf_counter() - start, torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
        dtype=torch.float64, device=device,
    )
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.MAX)
    seconds, allocated, reserved = totals.tolist()
    rate = steps / seconds
    report = {
        "world_size": world_size, "batch_size_per_gpu": batch_size, "bg_anchor_weight": bg_weight,
        "measured_steps": steps, "seconds": seconds, "steps_per_sec": rate,
        "samples_per_sec": rate * batch_size * world_size,
        "peak_allocated_gib": allocated / 2**30, "peak_reserved_gib": reserved / 2**30,
        "projected_8gpu_samples_per_sec": rate * batch_size * 8,
        "projected_8gpu_20k_hours": 20_000 / rate / 3600,
        "projected_8gpu_50k_hours": 50_000 / rate / 3600,
    }
    if rank == 0:
        result = json.dumps(report, indent=2, allow_nan=False)
        (output_dir / "benchmark.json").write_text(result + "\n")
        print(result, flush=True)


def train(args, config, data_config, rank, world_size, device):
    settings = config.train
    output_dir = Path(config.eval.output_dir)
    utils.seed_everything(config.seed)
    bf16 = settings.precision == "bf16"
    raw_model = SteerSigLIP2SO400M(
        token_gate=config.token_gate, frozen_dtype=torch.bfloat16 if bf16 else torch.float32,
        attn_implementation="sdpa" if bf16 else "eager",
    ).to(device)
    parameters = [p for p in raw_model.parameters() if p.requires_grad]
    connector = list(raw_model.connector.parameters())
    connector_ids = {id(p) for p in connector}
    optimizer = torch.optim.AdamW([
        {"params": connector, "weight_decay": 0.01},
        {"params": [p for p in parameters if id(p) not in connector_ids], "weight_decay": 0.1},
    ], lr=settings.initial_lr, fused=True)

    def lr_factor(step):
        progress = min(step / settings.cos_decay_steps, 1.0)
        floor = settings.final_lr / settings.initial_lr
        return floor + (1 - floor) * (0.5 + 0.5 * math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    model = raw_model
    if dist.is_initialized():
        model = DistributedDataParallel(raw_model, device_ids=[device.index], broadcast_buffers=False)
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
            "batch_size", "num_workers", "precision", "initial_lr", "final_lr",
            "cos_decay_steps", "max_grad_norm",
        )},
    }
    step = restore_checkpoint(
        args, raw_model, optimizer, scheduler, layout, settings.bg_anchor_weight, output_dir,
    )
    epoch, consumed = divmod(step, batches_per_epoch)
    benchmark = args.benchmark_steps > 0
    warmup_steps = step + args.benchmark_warmup
    end = warmup_steps + args.benchmark_steps if benchmark else settings.train_iters
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Trainable parameters: {sum(p.numel() for p in parameters):,}", flush=True)
    criterion = SoftCrossEntropyLoss()
    model.train()
    start = None
    best_pmass = -1.0
    with ExitStack() as stack:
        if rank == 0:
            jsonl = stack.enter_context((output_dir / "metrics.jsonl").open("a", buffering=1))
            writer = stack.enter_context(SummaryWriter(
                log_dir=output_dir / "tensorboard", purge_step=step + 1 if args.resume else None,
            ))

        def log(metrics):
            if rank == 0:
                jsonl.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
                for name, value in metrics.items():
                    writer.add_scalar(name, value, step)

        if benchmark and step == warmup_steps:
            torch.cuda.synchronize()
            if dist.is_initialized():
                dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()

        while step < end:
            seed = config.seed + epoch * world_size + rank
            utils.seed_everything(seed)
            loader.generator.manual_seed(seed)
            if loaders["train_sampler"] is not None:
                loaders["train_sampler"].set_epoch(epoch)
            batches = itertools.islice(loader, consumed, None)
            for batch in batches:
                lr = optimizer.param_groups[0]["lr"]
                metrics = train_step(model, raw_model, batch, criterion, optimizer, settings, device, world_size)
                scheduler.step()
                step += 1
                if step % settings.log_every == 0 or args.check_grads:
                    values = {name: value.item() for name, value in metrics.items()}
                    log({"trainer/lr": lr, **values})
                    if args.check_grads:
                        if not all(math.isfinite(value) for value in values.values()):
                            raise RuntimeError(f"Non-finite training statistics at step {step}: {values}")
                        # The head opens first, then the scalar gates, then attention and connector.
                        expected = ("lin_seg_head", "attn_gate", "cross_attn", "connector")
                        count = 4 if step >= 3 else step
                        if not all(values[f"trainer/{group}_grad_norm"] > 0 for group in expected[:count]):
                            raise RuntimeError(f"Zero component gradient at step {step}: {values}")
                        if rank == 0:
                            print(json.dumps({"step": step, **values}, allow_nan=False), flush=True)

                if benchmark and step == warmup_steps:
                    torch.cuda.synchronize()
                    if dist.is_initialized():
                        dist.barrier()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                if not benchmark:
                    evaluate = config.eval.every_n_steps
                    if evaluate and (step % evaluate == 0 or step == end):
                        val_metrics = validate(raw_model, loaders["val"], criterion, device, bf16, world_size)
                        log(val_metrics)
                        if rank == 0 and val_metrics.get("pmass/val/AVG", -1.0) > best_pmass:
                            best_pmass = val_metrics["pmass/val/AVG"]
                            save_checkpoint(output_dir, raw_model, optimizer, scheduler, step, layout,
                                            settings.bg_anchor_weight, filename="best.pt")
                    interval = config.eval.checkpoint_every
                    if rank == 0 and interval and (step % interval == 0 or step == end):
                        save_checkpoint(output_dir, raw_model, optimizer, scheduler, step, layout,
                                        settings.bg_anchor_weight, filename="last.pt")
                        if step % 10_000 == 0 or step == end:
                            save_checkpoint(output_dir, raw_model, optimizer, scheduler, step, layout,
                                            settings.bg_anchor_weight, filename=f"step_{step}.pt")
                if step == end:
                    break
            epoch += 1
            consumed = 0
        if benchmark:
            report_benchmark(output_dir, start, device, args.benchmark_steps, world_size,
                             settings.batch_size, settings.bg_anchor_weight, rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/steer_rae_so400m.yaml")
    parser.add_argument("--data-config", default="configs/data_local.yaml")
    parser.add_argument("--bg-anchor-weight", type=float)
    parser.add_argument("--token-gate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int, help="Per-GPU batch size")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-steps", type=int, help="Final optimizer step, including restored steps")
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--allowed-datasets", nargs="+")
    parser.add_argument("--benchmark-steps", type=int, default=0)
    parser.add_argument("--benchmark-warmup", type=int, default=10)
    parser.add_argument("--check-grads", action="store_true")
    branch = parser.add_mutually_exclusive_group()
    branch.add_argument("--resume")
    branch.add_argument("--warm-start")
    args = parser.parse_args()
    config, data_config = utils.load_config(args.config, args.data_config)
    overrides = {
        "train.bg_anchor_weight": args.bg_anchor_weight, "token_gate": args.token_gate,
        "eval.output_dir": args.output_dir, "train.batch_size": args.batch_size,
        "train.num_workers": args.num_workers, "train.train_iters": args.max_steps,
        "eval.every_n_steps": args.eval_every, "eval.checkpoint_every": args.checkpoint_every,
        "data.allowed_datasets": args.allowed_datasets,
    }
    for key, value in overrides.items():
        if value is not None:
            OmegaConf.update(config, key, value)
    if config.train.precision not in {"bf16", "fp32"} or not (
        math.isfinite(config.train.bg_anchor_weight) and config.train.bg_anchor_weight >= 0
    ):
        parser.error("Use bf16 or fp32 and a finite nonnegative background anchor weight.")
    if min(args.benchmark_steps, args.benchmark_warmup, config.eval.every_n_steps,
           config.eval.checkpoint_every, config.train.num_workers) < 0 or min(
        config.train.batch_size, config.train.train_iters, config.train.log_every,
        config.train.cos_decay_steps,
    ) <= 0:
        parser.error("Counts must be nonnegative and batch size, training steps, logging and decay positive.")

    launched = "LOCAL_RANK" in os.environ
    local_rank = int(os.environ["LOCAL_RANK"]) if launched else 0
    device = torch.device("cuda", local_rank)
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
