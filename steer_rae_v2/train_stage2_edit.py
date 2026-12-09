"""BF16 DDP training on pre-encoded paired edits."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torchvision.utils import save_image
import yaml

from .dataset_edit import EditLatents
from .incontext_dit import MODES
from .lora import extract_trainable_state_dict, load_trainable_state_dict
from .unified_editor import DEFAULT_ROOT, build_editor


def atomic_save(path, value):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


@torch.no_grad()
def validate(model, examples, device, directory, step, weight):
    model.eval()
    losses, grid = [], []
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.autocast(device.type, dtype=torch.bfloat16):
        torch.manual_seed(3407)
        for batch in examples:
            batch = move_batch(batch, device)
            losses.append(model.compute_loss(**batch, bg_reg_weight=weight).item())
            edited = model.sample_edit(src_images=batch["src_images"], z_src=batch["z_src"],
                                       instructions=batch["instructions"], steps=12)
            grid.extend(((batch["src_images"][0].float().cpu() + 1) / 2,
                         edited[0].cpu(), model.decode(batch["z_tgt"])[0].cpu()))
    save_image(torch.stack(grid), directory / f"val-{step:07d}.png", nrow=3)
    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steer-mode", choices=MODES)
    parser.add_argument("--stage1-ckpt", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Run a synthetic no-grad RF loss on the release")
    parser.add_argument("--max-steps", type=int, help="Stop after this optimizer step")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    mode = args.steer_mode or config["steer_mode"]
    root = args.root
    directory = args.output or root / "outputs/steer_rae_v2_stage2" / mode
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device(f"cuda:{os.getenv('LOCAL_RANK', 0)}" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    torch.manual_seed(config.get("seed", 3407))
    stage1 = args.stage1_ckpt
    if not stage1 and not args.resume and not args.dry_run and mode != "unsteered":
        selected = config.get("stage1_ckpt")
        if mode != config["steer_mode"] or not selected:
            arm = "vanilla" if mode in ("vanilla_steer", "vanilla_gated") else "anchored"
            selected = f"outputs/steer_rae_v2_stage1_{arm}/best.pt"
        stage1 = root / selected
    model = build_editor(root, mode, stage1, device,
                         gradient_checkpointing=config["gradient_checkpointing"])
    count = sum(param.numel() for param in model.parameters() if param.requires_grad)
    accum = config["grad_accum"]
    if rank == 0:
        print(json.dumps(dict(mode=mode, trainable=count, global_batch=world * config["batch_size"] * accum)))
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if saved:
        if saved["steer_mode"] != mode:
            raise ValueError("Resume checkpoint and requested steer mode differ")
        load_trainable_state_dict(model, saved["state_dict"])
        if model.steer is not None:
            model.steer.text_layer = saved.get("text_layer", -1)
    if args.dry_run:
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            z_src = torch.randn(1, 256, 1152, device=device)
            loss = model(z_src=z_src, z_tgt=z_src, src_images=torch.zeros(1, 3, 224, 224, device=device),
                         instructions=["Change the color to blue."])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite dry-run loss")
            if rank == 0:
                print(f"dry_run_loss={loss.item():.6f}")
        if world > 1:
            dist.destroy_process_group()
        return

    data_dir = args.data_dir or root / "data/steer_rae_v2_latents"
    data = EditLatents(data_dir, include_pixels=mode != "unsteered")
    sampler = DistributedSampler(data, num_replicas=world, rank=rank, seed=config.get("seed", 3407))
    workers = config.get("num_workers", 4)
    loader = DataLoader(data, batch_size=config["batch_size"], sampler=sampler, num_workers=workers,
                        pin_memory=device.type == "cuda", persistent_workers=workers > 0, drop_last=True)
    if len(loader) == 0:
        raise ValueError("The training split is smaller than a per-rank minibatch")
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
        dev = EditLatents(data_dir, split="dev")
        val = DataLoader(Subset(dev, range(min(config.get("val_examples", 4), len(dev)))), batch_size=1)
    model.train()
    wrapped = DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=False, broadcast_buffers=False,
        gradient_as_bucket_view=True,
    ) if world > 1 else model
    regular, adapters = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (adapters if name.startswith("steer.") else regular).append(param)
    optimizer = torch.optim.AdamW([{"params": regular, "lr": config["lr"]},
                                   {"params": adapters, "lr": config["steer_lr"]}],
                                  weight_decay=config.get("weight_decay", .01), foreach=False)
    total = config["max_steps"]
    warmup = min(config["warmup_steps"], total)
    def schedule(index):
        if index < warmup:
            return (index + 1) / warmup
        progress = (index - warmup) / max(1, total - warmup)
        return .5 * (1 + math.cos(math.pi * min(1., progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    step = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step = saved["step"]
        del saved
    limit = total if args.max_steps is None else min(args.max_steps, total)
    if limit < 1:
        parser.error("--max-steps must be positive")
    micro = step * accum
    epoch, offset = divmod(micro, len(loader))
    sampler.set_epoch(epoch)
    batches = iter(loader)
    for _ in range(offset):
        next(batches)
    weight = config.get("bg_reg_weight", .1) if mode in ("anchored_steer", "mask_only", "anchored_gated") else 0.
    while step < limit:
        torch.manual_seed(config.get("seed", 3407) + step * world + rank)
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        for index in range(accum):
            try:
                batch = next(batches)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                batches = iter(loader)
                batch = next(batches)
            sync = wrapped.no_sync() if world > 1 and index + 1 < accum else nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    loss = wrapped(**move_batch(batch, device), bg_reg_weight=weight) / accum
                loss.backward()
                total_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(regular + adapters, 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        if world > 1:
            dist.all_reduce(total_loss)
        if rank == 0:
            avg_loss = total_loss.item() / world
            print(f"step={step} loss={avg_loss:.6f} lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
            with (directory / "train_metrics.jsonl").open("a") as fh:
                fh.write(json.dumps({"step": step, "loss": avg_loss, "lr": optimizer.param_groups[0]["lr"]}) + "\n")
        evaluate = step % config["val_interval"] == 0 or step == limit
        save = step % config["checkpoint_interval"] == 0 or step == limit
        if rank == 0 and evaluate:
            vloss = validate(model, val, device, directory, step, weight)
            print(f"step={step} val_loss={vloss:.6f}", flush=True)
            with (directory / "val_metrics.jsonl").open("a") as fh:
                fh.write(json.dumps({"step": step, "val_loss": vloss}) + "\n")
        if rank == 0 and save:
            atomic_save(directory / "last.pt", dict(step=step, steer_mode=mode, config=config,
                        text_layer=getattr(model.steer, "text_layer", -1),
                        state_dict=extract_trainable_state_dict(model), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict()))
        if world > 1 and (save or evaluate):
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
