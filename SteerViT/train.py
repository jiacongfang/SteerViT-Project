import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from steervit import train_utils as utils
from steervit.model import SteerViT
from steervit.objectives import absent_pairs, training_objective
from steervit.train_data import ReferentialSegmentationDataset


def launched_with_torchrun():
    # The cluster's single-node jobs also export RANK, but omit LOCAL_RANK.
    return 'RANK' in os.environ and 'LOCAL_RANK' in os.environ


def setup_ddp(rank, local_rank, world_size):
    torch.cuda.set_device(local_rank)
    if not launched_with_torchrun():
        os.environ['MASTER_ADDR'] = 'localhost'
        port = 10000 + int(os.environ.get('SLURM_JOB_ID', 0)) % 50000
        os.environ['MASTER_PORT'] = os.environ.get('STEERVIT_MASTER_PORT', str(port))
    dist.init_process_group(
        'nccl', rank=rank, world_size=world_size, timeout=timedelta(hours=10)
    )


def is_main_process():
    return dist.get_rank() == 0


def configure_trainable_parameters(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(any(part in name for part in utils.TRAINABLE_COMPONENTS))


def make_optimizer_and_scheduler(model, config):
    connector_params = list(model.connector.parameters())
    connector_ids = {id(parameter) for parameter in connector_params}
    steering_params = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in connector_ids
    ]
    settings = config.train.optim
    initial_lr = float(settings.initial_lr) * settings.lr_scaling_coeff_ddp
    final_lr = float(settings.final_lr) * settings.lr_scaling_coeff_ddp
    optimizer = optim.AdamW(
        [
            {'params': connector_params, 'weight_decay': 0.01},
            {'params': steering_params, 'weight_decay': 0.1},
        ],
        lr=initial_lr,
    )

    def cosine_then_const(step):
        ratio = final_lr / initial_lr
        if step >= settings.cos_decay_steps:
            return ratio
        cosine = 0.5 * (1.0 + math.cos(math.pi * step / settings.cos_decay_steps))
        return ratio + (1.0 - ratio) * cosine

    return optimizer, LambdaLR(optimizer, lr_lambda=cosine_then_const)


class LocalMetrics:
    def __init__(self, config, step, wandb_run_id):
        from torch.utils.tensorboard import SummaryWriter

        output_dir = Path(config.eval.checkpoint_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.wandb_run = utils.init_wandb(config, resume_run_id=wandb_run_id)
        self.run_id = self.wandb_run.id if self.wandb_run else None
        name = config.wandb.run_name.lower()
        self.jsonl = (output_dir / f'{name}_metrics.jsonl').open('a', buffering=1)
        self.tensorboard = SummaryWriter(
            log_dir=output_dir / 'tensorboard' / name, purge_step=step or None
        )

    def log(self, metrics, step):
        self.jsonl.write(json.dumps({'step': step, **metrics}) + '\n')
        for name, value in metrics.items():
            self.tensorboard.add_scalar(name, value, step)
        if self.wandb_run:
            self.wandb_run.log(metrics, step=step)

    def close(self):
        self.jsonl.close()
        self.tensorboard.close()
        if self.wandb_run:
            self.wandb_run.finish()


class SoftCrossEntropyLoss(nn.Module):
    def forward(self, logits, targets, reduction='mean', bbox=None):
        if not bbox:
            log_probs = F.log_softmax(logits, dim=-1)
            loss = -(targets * log_probs).sum(dim=-1)
            return loss if reduction is None else loss.mean()


def segmentation_loss(model, criterion, images, texts, targets, bf16, reduction='mean'):
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=bf16):
        logits = model(images, texts, return_segmentation_logits=True)
    # Evaluate the patch loss and probability-mass metric in fp32 under autocast.
    logits = logits.float().flatten(1)
    return logits, criterion(logits, targets.flatten(1), reduction=reduction)


@torch.no_grad()
def run_validation(model, loader, criterion, device, bf16):
    torch.cuda.empty_cache()
    model.eval()
    sums = defaultdict(float)
    counts = defaultdict(int)
    presence = []
    rng = random.Random(model.config.get('seed', 42))
    evaluate_calibration = 'neg_ratio' in model.config['train']
    for sample in tqdm(loader, desc='Running Validation', disable=not is_main_process()):
        images = sample['image'].to(device, non_blocking=True)
        targets = sample['target_patch_wise'].to(device, non_blocking=True)
        logits, loss = segmentation_loss(
            model, criterion, images, sample['prompt'], targets, bf16, reduction=None
        )
        joint = model.with_null_sink(logits)
        if joint is not logits:
            loss = -(targets * joint.log_softmax(dim=-1)[:, :-1]).sum(dim=-1)
        pmass = (joint.softmax(dim=-1)[:, :logits.size(-1)] * (targets.flatten(1) > 0)).sum(dim=-1)
        if evaluate_calibration:
            masks = sample['target_pixel_wise'].to(device)
            probs = logits.sigmoid().reshape(-1, 1, masks.size(1) // model.patch_size, masks.size(2) // model.patch_size)
            foreground = F.interpolate(probs, size=masks.shape[-2:], mode='bilinear', align_corners=False)[:, 0] >= 0.5
            union = (foreground | masks).sum(dim=(1, 2))
            iou = torch.where(union > 0, (foreground & masks).sum(dim=(1, 2)) / union.clamp_min(1), 1.)
            sums['iou/val/AVG'] += iou.sum().item()
            sources, donors = absent_pairs(sample['image_id'], sample['prompt'], 0.25, rng)
            if sources:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    neg_logits = model(images[sources], [sample['prompt'][index] for index in donors],
                                       return_segmentation_logits=True)
                presence.extend(zip(model.presence_from_logits(logits[sources]).tolist(),
                                    model.presence_from_logits(neg_logits).tolist()))
        for dataset, sample_loss, mass in zip(sample['dataset'], loss.tolist(), pmass.tolist()):
            for name in ('AVG', dataset):
                sums[f'loss/val/{name}'] += sample_loss
                sums[f'pmass/val/{name}'] += mass
                counts[name] += 1

    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (dict(sums), dict(counts), presence))
    sums.clear()
    counts.clear()
    presence = []
    for rank_sums, rank_counts, rank_presence in gathered:
        presence.extend(rank_presence)
        for key, value in rank_sums.items():
            sums[key] += value
        for name, count in rank_counts.items():
            counts[name] += count

    torch.cuda.empty_cache()
    if not counts['AVG']:
        raise ValueError('The validation split is empty')
    metrics = {key: value / counts[key.split('/', 2)[2]] for key, value in sorted(sums.items())}
    if presence:
        from sklearn.metrics import roc_auc_score
        positives, negatives = zip(*presence)
        metrics['absent_auroc/val/AVG'] = roc_auc_score([1] * len(positives) + [0] * len(negatives),
                                                        positives + negatives)
    return metrics


def training_batches(loader, start_batch, accum_steps):
    for batch_index, sample in enumerate(loader):
        if batch_index < start_batch:
            continue
        start = batch_index - batch_index % accum_steps
        group_size = min(accum_steps, len(loader) - start)
        yield batch_index, sample, group_size, batch_index + 1 == start + group_size


def train_epoch(model, criterion, optimizer, scheduler, loaders, config, device, metrics,
                step, epoch, start_batch, best_metric, layout, wandb_run_id):
    model.train()
    model.module.text_model.eval()
    train_loader = loaders['train']
    train_sampler = loaders['train_sampler']
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    epoch_seed = config.seed + epoch * dist.get_world_size() + dist.get_rank()
    utils.seed_everything(epoch_seed)
    train_loader.generator.manual_seed(epoch_seed)
    bf16 = config.train.precision == 'bf16'
    accum_steps = config.train.grad_accum_steps
    running_loss = torch.zeros((), device=device)
    running_components = defaultdict(lambda: torch.zeros((), device=device))
    optimizer.zero_grad()
    batches = training_batches(train_loader, start_batch, accum_steps)
    progress = tqdm(batches, total=len(train_loader) - start_batch, desc='train',
                    disable=not is_main_process())
    validation_key = f'{config.eval.save_metric}/val/AVG'
    for batch_index, sample, group_size, update in progress:
        # no_sync must cover both the forward and backward of each intermediate batch.
        sync = nullcontext() if update else model.no_sync()
        with sync:
            loss, components, num_neg = training_objective(model, model.module, sample, config.train, device)
            (loss if group_size == 1 else loss / group_size).backward()
        running_loss += loss.detach()
        for name, value in components.items():
            running_components[name] += value.detach()
        running_components['num_negatives'] += num_neg
        if not update:
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=config.train.optim.max_grad_norm
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        means = torch.stack([running_loss, *running_components.values()]) / group_size
        dist.all_reduce(means)
        means /= dist.get_world_size()
        if metrics is not None:
            values = {
                'trainer/loss': means[0].item(),
                **{f'loss/train/{name}': value for name, value in zip(running_components, means[1:].tolist())},
                'trainer/grad_norm': grad_norm.item(),
                'trainer/lr': optimizer.param_groups[0]['lr'],
            }
            metrics.log(values, step)
            progress.set_postfix(loss=values['trainer/loss'], lr=values['trainer/lr'])
        running_loss.zero_()
        running_components.clear()

        suffixes = []
        validation_metric = None
        if config.eval.every_n_steps and step % config.eval.every_n_steps == 0:
            # Uneven shards can have different numbers of batches. Avoid DDP's
            # forward collectives during evaluation by calling the local module.
            validation = run_validation(model.module, loaders['val'], criterion, device, bf16)
            if metrics is not None:
                metrics.log(validation, step)
            validation_metric = validation[validation_key]
            improved = (
                validation_metric > best_metric if config.eval.save_metric == 'pmass'
                else validation_metric < best_metric
            )
            if improved:
                best_metric = validation_metric
                suffixes.append('best')
            suffixes.append('last')
            model.train()
            model.module.text_model.eval()

        if config.eval.checkpoint_every and step % config.eval.checkpoint_every == 0:
            suffixes.append(str(step))
        if step == config.train.train_iters and 'last' not in suffixes:
            suffixes.append('last')
        for suffix in suffixes:
            utils.save_checkpoint(
                model, optimizer, scheduler, step, best_metric, config, suffix,
                epoch=epoch, batches_consumed=batch_index + 1, batches_per_epoch=len(train_loader),
                validation_metric=validation_metric, training_layout=layout, wandb_run_id=wandb_run_id,
            )
        if step >= config.train.train_iters:
            break

    return step, best_metric


def resume_position(checkpoint, training_layout, batches_per_epoch, accum_steps):
    step = checkpoint['training_step'] or 0
    if checkpoint['epoch'] is None:
        # Official checkpoints store the number of completed optimizer updates.
        steps_per_epoch = math.ceil(batches_per_epoch / accum_steps)
        epoch, updates_in_epoch = divmod(step, steps_per_epoch)
        return epoch, updates_in_epoch * accum_steps

    epoch = checkpoint['epoch']
    consumed = checkpoint['batches_consumed']
    if (checkpoint['training_layout'] != training_layout
            or checkpoint['batches_per_epoch'] != batches_per_epoch):
        if is_main_process():
            print(f'Training layout changed; resuming at the start of epoch {epoch + 1}.', flush=True)
        return epoch + 1, 0
    if consumed == batches_per_epoch:
        return epoch + 1, 0
    return epoch, consumed


def trainer(rank, local_rank, world_size, config, data_config, checkpoint_path=None, init_weights=None):
    setup_ddp(rank, local_rank, world_size)
    metrics = None
    try:
        device = torch.device('cuda', local_rank)
        utils.seed_everything(config.seed)
        if config.train.precision not in ('fp32', 'bf16'):
            raise ValueError('train.precision must be fp32 or bf16')
        if config.train.precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise ValueError('This CUDA device does not support train.precision=bf16')
        accum_steps = config.train.grad_accum_steps
        if type(accum_steps) is not int or accum_steps < 1:
            raise ValueError('train.grad_accum_steps must be a positive integer')
        if config.eval.save_metric not in ('pmass', 'loss'):
            raise ValueError('eval.save_metric must be pmass or loss')

        model = SteerViT(config).to(device)
        configure_trainable_parameters(model)
        if is_main_process():
            total = sum(parameter.numel() for parameter in model.parameters())
            trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
            print(f'Total parameters: {total:,}\nTrainable parameters: {trainable:,} ({100 * trainable / total:.2f}%)',
                  flush=True)

        allowed_datasets = (config.get('data') or {}).get('allowed_datasets')
        if allowed_datasets is None:
            allowed_datasets = (data_config.get('data') or {}).get('allowed_datasets')
        if allowed_datasets is None:
            allowed_datasets = data_config.get('allowed_datasets')
        if 'neg_ratio' in config.train and (
                data_config.dataset != 'JonaRuthardt/SteerViT'
                or set(allowed_datasets or []) != {'coco', 'visual genome'}):
            raise ValueError('The V2 ablations require the COCO and Visual Genome subset of JonaRuthardt/SteerViT')
        datasets = {
            name: ReferentialSegmentationDataset(
                data_config, split, transforms=model.get_transforms(),
                img_res=model.image_size[0], patch_size=model.patch_size,
                allowed_datasets=allowed_datasets,
                color_guard=config.train.get('color_guard', False),
            )
            for name, split in (('train', 'train'), ('val', 'validation'))
        }
        loaders = utils.get_dataloaders(datasets, rank, world_size, config)
        batches_per_epoch = len(loaders['train'])
        if not batches_per_epoch:
            raise ValueError('The training split cannot fill one batch per rank')

        optimizer, scheduler = make_optimizer_and_scheduler(model, config)
        model = DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )
        criterion = SoftCrossEntropyLoss()
        layout = {
            'world_size': world_size,
            'batch_size': config.train.batch_size,
            'grad_accum_steps': accum_steps,
            'seed': config.seed,
            'train_size': len(datasets['train']),
            'dataset': data_config.dataset,
            'allowed_datasets': list(allowed_datasets) if allowed_datasets is not None else None,
        }
        step = epoch = start_batch = 0
        best_metric = -1 if config.eval.save_metric == 'pmass' else float('inf')
        wandb_run_id = None
        if checkpoint_path:
            checkpoint = utils.load_checkpoint(checkpoint_path, model, optimizer, scheduler)
            step = checkpoint['training_step'] or 0
            epoch, start_batch = resume_position(checkpoint, layout, batches_per_epoch, accum_steps)
            if checkpoint['save_metric'] is not None:
                best_metric = checkpoint['save_metric']
            wandb_run_id = checkpoint['wandb_run_id']
            if is_main_process():
                print(f'Resuming after {step} optimizer updates at epoch {epoch}, batch {start_batch}.',
                      flush=True)
        elif init_weights:
            utils.load_checkpoint(init_weights, model)
            if is_main_process():
                print(f'Initialized model weights (step=0, fresh optimizer) from {init_weights}.', flush=True)

        if is_main_process():
            metrics = LocalMetrics(config, step, wandb_run_id)
        run_id = [metrics.run_id if metrics is not None else None]
        dist.broadcast_object_list(run_id, src=0)

        if config.eval.init_eval:
            validation = run_validation(
                model.module, loaders['val'], criterion, device, config.train.precision == 'bf16'
            )
            if metrics is not None:
                metrics.log(validation, step)
            if not checkpoint_path:
                best_metric = validation[f'{config.eval.save_metric}/val/AVG']

        while step < config.train.train_iters:
            started = time.monotonic()
            if metrics is not None:
                metrics.log({'trainer/epoch': epoch}, step)
            step, best_metric = train_epoch(
                model, criterion, optimizer, scheduler, loaders, config, device, metrics,
                step, epoch, start_batch, best_metric, layout, run_id[0],
            )
            if metrics is not None:
                metrics.log({'trainer/epoch_time': (time.monotonic() - started) / 60}, step)
            epoch += 1
            start_batch = 0
        if is_main_process():
            print(f'Completed {step} optimizer updates.', flush=True)
    finally:
        try:
            if metrics is not None:
                metrics.close()
        finally:
            dist.destroy_process_group()


def spawn_trainer(rank, world_size, config, data_config, checkpoint_path, init_weights=None):
    trainer(rank, rank, world_size, config, data_config, checkpoint_path, init_weights)


def main():
    parser = argparse.ArgumentParser(description='SteerViT Training Script')
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--data_config', '--data-config', default='configs/data.yaml')
    parser.add_argument('--resume', '--checkpoint', dest='checkpoint',
                        help='Local .pth checkpoint to resume from')
    parser.add_argument('--init-weights', dest='init_weights',
                        help='Local .pth checkpoint to initialize weights from (step=0, fresh optimizer)')
    args, overrides = parser.parse_known_args()
    config, data_config = utils.load_config(args.config, args.data_config, args.checkpoint, overrides)
    if launched_with_torchrun():
        trainer(
            int(os.environ['RANK']), int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE']),
            config, data_config, args.checkpoint, args.init_weights,
        )
        return

    world_size = torch.cuda.device_count()
    if world_size == 0:
        parser.error('Training requires at least one CUDA GPU')
    if world_size == 1:
        spawn_trainer(0, world_size, config, data_config, args.checkpoint, args.init_weights)
    else:
        print(f'Starting local NCCL training on {world_size} visible GPUs.', flush=True)
        torch.multiprocessing.spawn(
            spawn_trainer, args=(world_size, config, data_config, args.checkpoint, args.init_weights),
            nprocs=world_size, join=True,
        )


if __name__ == '__main__':
    main()
