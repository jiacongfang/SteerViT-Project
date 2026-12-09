"""Verify the official inference path and five full-objective updates on one A800."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SteerViT"))
from steervit.model import SteerViT
from steervit.objectives import training_objective
from steervit.train_data import ReferentialSegmentationDataset
from steervit.train_utils import load_checkpoint, save_checkpoint, seed_everything
from train import (LocalMetrics, SoftCrossEntropyLoss, configure_trainable_parameters,
                   make_optimizer_and_scheduler, run_validation)


def reference_class():
    revision = "3f57d364357d55588d2d9a3424109486cc70f8f8"
    with patch.dict(sys.modules):
        for name in ("crossattention", "backbone", "model"):
            path = f"SteerViT/src/steervit/{name}.py"
            source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{path}"])
            module = types.ModuleType(f"steervit.{name}")
            sys.modules[module.__name__] = module
            exec(compile(source, f"{revision}:{path}", "exec"), module.__dict__)
        return module.SteerViT


@torch.no_grad()
def predictions(model, images, prompts):
    features = model(images, prompts)
    return features.cpu(), model.get_heatmap_logits(features).cpu()


def trainable_count(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def official_parity(device):
    checkpoint = ROOT / "checkpoints/steervit_dinov2_base.pth"
    images = torch.randn(2, 3, 336, 336, device=device)
    prompts = ["the red bus on the right", "a dog beside the window"]
    ref = reference_class().from_pretrained(checkpoint, device)
    expected = predictions(ref, images, prompts)
    del ref
    current = SteerViT.from_pretrained(checkpoint, device)
    actual = predictions(current, images, prompts)
    configure_trainable_parameters(current)
    keys = {name for name, param in current.named_parameters() if param.requires_grad}
    stored = set(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"])
    assert keys <= stored and stored - keys <= {"textPE.weight"}, (keys - stored, stored - keys)
    diff = {name: (left - right).abs().max().item()
            for name, left, right in zip(("feature_diff", "logit_diff"), expected, actual)}
    assert max(diff.values()) == 0, diff
    return {"vanilla": trainable_count(current), "unused_official_keys": sorted(stored - keys), **diff}


def group_gradients(model):
    groups = {name: [] for name in ("token_gate", "null_logit", "cross_attn", "connector", "lin_seg_head")}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        for group in groups:
            if (group == "cross_attn" and ".cross_attn." in name) or (group != "cross_attn" and group in name):
                groups[group].append(param.grad.detach().norm())
                break
    return {name: torch.stack(norms).norm().item() if norms else 0. for name, norms in groups.items()}


def main(output):
    device = torch.device("cuda", 0)
    assert torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name(device)
    cfg = OmegaConf.load(ROOT / "configs/vision_ab_full.yaml")
    data = OmegaConf.load(ROOT / "configs/data_local.yaml")
    assert data.dataset == "JonaRuthardt/SteerViT" and list(cfg.data.allowed_datasets) == ["coco", "visual genome"]
    seed_everything(cfg.seed)
    audit = official_parity(device)
    gc.collect()
    torch.cuda.empty_cache()
    model = SteerViT(cfg).to(device)
    configure_trainable_parameters(model)
    audit.update(full=trainable_count(model))
    audit["delta"] = audit["full"] - audit["vanilla"]
    assert audit["delta"] == 9217, audit
    print(json.dumps(audit), flush=True)
    model.train()
    model.text_model.eval()
    optimizer, scheduler = make_optimizer_and_scheduler(model, cfg)
    wrapped = DistributedDataParallel(model, device_ids=[0], find_unused_parameters=True)
    kwargs = dict(transforms=model.get_transforms(), patch_size=model.patch_size, img_res=336,
                  allowed_datasets=cfg.data.allowed_datasets, color_guard=cfg.train.color_guard)
    train = ReferentialSegmentationDataset(data, "train", **kwargs)
    loader = DataLoader(train, shuffle=True, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
                        pin_memory=True, generator=torch.Generator().manual_seed(cfg.seed))
    cfg.eval.checkpoint_dir = str(output)
    metrics = LocalMetrics(cfg, 0, None)
    records = []
    iterator = iter(loader)
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, 6):
        sample = next(iterator)
        assert len(sample["image"]) == 32
        if step == 1:
            test_images = sample["image"][:2].to(device)
            test_prompts = sample["prompt"][:2]
            with torch.no_grad():
                torch.testing.assert_close(model(test_images, test_prompts), model(test_images), atol=0, rtol=0)
        torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        total, losses, negatives = training_objective(wrapped, model, sample, cfg.train, device)
        assert negatives == 8
        total.backward()
        gradients = group_gradients(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.optim.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        milliseconds = (time.perf_counter() - started) * 1000
        record = {f"loss/train/{name}": value.item() for name, value in losses.items()}
        record.update({f"grad/{name}": value for name, value in gradients.items()})
        record.update(step_ms=milliseconds, total=total.item(), negatives=negatives)
        print(json.dumps({"step": step, **record}, allow_nan=False), flush=True)
        metrics.log(record, step)
        records.append(record)
    del iterator
    assert all(max(record[f"grad/{name}"] for record in records) > 0 for name in gradients)
    audit["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    audit["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    assert audit["peak_reserved_gib"] * 2**30 < 40e9, audit
    model.eval()
    expected = predictions(model, test_images, test_prompts)
    with torch.no_grad():
        model.set_gate_factor(0)
        torch.testing.assert_close(model(test_images, test_prompts), model(test_images), atol=0, rtol=0)
        model.set_gate_factor(1)
        presence = model.get_presence_score(test_images, test_prompts)
        maps = model.get_calibrated_heatmaps(test_images, test_prompts)
        assert maps.shape == (2, 1, 336, 336) and maps.min() >= 0 and maps.max() <= 1
        assert presence.shape == (2,) and presence.min() >= 0 and presence.max() <= 1
    val = ReferentialSegmentationDataset(data, "validation", **kwargs)
    indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(cfg.seed))[:32].tolist()
    validation = run_validation(model, DataLoader(Subset(val, indices), batch_size=32),
                                SoftCrossEntropyLoss(), device, True)
    assert all(0 <= validation[f"{name}/val/AVG"] <= 1 for name in ("pmass", "iou", "absent_auroc"))
    metrics.log(validation, 5)
    metrics.close()
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        cfg.eval.checkpoint_dir = temporary
        save_checkpoint(model, optimizer, scheduler, 5, validation["pmass/val/AVG"], cfg, "smoke",
                        epoch=0, batches_consumed=5, batches_per_epoch=len(loader))
        checkpoint, = Path(temporary).glob("*.pth")
        del wrapped, model, optimizer, scheduler
        restored = SteerViT(cfg).to(device).eval()
        configure_trainable_parameters(restored)
        optimizer, scheduler = make_optimizer_and_scheduler(restored, cfg)
        metadata = load_checkpoint(checkpoint, restored, optimizer, scheduler)
        assert metadata["training_step"] == scheduler.last_epoch == 5
        assert all(int(state["step"]) == 5 for state in optimizer.state.values())
        actual = predictions(restored, test_images, test_prompts)
        audit["roundtrip_diff"] = max((left - right).abs().max().item() for left, right in zip(expected, actual))
        assert audit["roundtrip_diff"] == 0
    print(json.dumps({**audit, "val32": validation, "rank": dist.get_rank()}, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "SteerViT/outputs/smoke")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as rendezvous:
        dist.init_process_group("nccl", init_method=(Path(rendezvous).resolve() / "ddp").as_uri(),
                                rank=0, world_size=1, device_id=torch.device("cuda", 0))
        try:
            main(args.output.resolve())
        finally:
            dist.destroy_process_group()
