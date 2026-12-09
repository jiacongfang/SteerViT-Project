"""Sharded single-instruction evaluation. Ground-truth masks are scoring inputs only."""

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.models import alexnet
from torchvision.transforms.functional import to_pil_image, to_tensor

from .dataset_edit import coco_manifest, manifest_rows, parquet_rows, pixels, read_image
from .lora import load_trainable_state_dict
from .unified_editor import DEFAULT_ROOT, build_editor, snapshot


BENCHMARKS = ("pie_228", "pie_700", "magicbrush_test", "coco_32")


def pie_mask(runs):
    values = np.asarray(runs.split() if isinstance(runs, str) else runs, dtype=np.int64).reshape(-1, 2)
    mask = np.zeros(512 * 512, np.uint8)
    for start, length in values:
        if start < 0 or length < 0 or start > mask.size:
            raise ValueError("Invalid PIE mask")
        mask[start:start + length] = 255
    return Image.fromarray(mask.reshape(512, 512))


def pie_rows(root, suite):
    directory = root / "data/pie_bench"
    mapping = json.loads((directory / "mapping_file.json").read_text())
    pilot = set()
    if suite == "pie_228":
        pilot = {row["id"] for row in manifest_rows(root / "outputs/route1b_steer_rae/manifests/pie_v1_pilot12.json")}
        if len(pilot) != 12 or not pilot.issubset(mapping):
            raise ValueError("Invalid PIE pilot exclusions")
    result = []
    for key, row in sorted(mapping.items()):
        if suite == "pie_228" and (key in pilot or str(row["editing_type_id"]) not in ("1", "4", "5", "6", "7")):
            continue
        result.append((key, row))
    if len(result) != int(suite.split("_")[1]):
        raise ValueError(f"Incomplete {suite} mapping")
    return result


def benchmark_size(args):
    if args.benchmark.startswith("pie"):
        return len(pie_rows(args.root, args.benchmark))
    if args.benchmark == "coco_32":
        size = len(manifest_rows(coco_manifest(args.root)))
        if size != 32:
            raise ValueError(f"Expected 32 COCO scenes, found {size}")
        return size
    import pyarrow.parquet as pq
    files = sorted((args.root / "data/magicbrush/data").glob("test-*.parquet"))
    if not files:
        raise FileNotFoundError("Missing MagicBrush test parquet")
    return sum(pq.ParquetFile(path).metadata.num_rows for path in files)


def records(args):
    root = args.root
    if args.benchmark.startswith("pie"):
        for index, (key, row) in enumerate(pie_rows(root, args.benchmark)):
            if index % args.num_shards == args.shard_idx:
                yield index, dict(id=key, source=read_image(row["image_path"], root / "data/pie_bench/annotation_images"),
                                  mask=pie_mask(row["mask"]), instruction=row["editing_instruction"],
                                  src_caption=row["original_prompt"].translate(str.maketrans("", "", "[]")),
                                  tgt_caption=row["editing_prompt"].translate(str.maketrans("", "", "[]")))
    elif args.benchmark == "coco_32":
        for index, row in enumerate(manifest_rows(coco_manifest(root))):
            if index % args.num_shards == args.shard_idx:
                instruction = row.get("editing_instruction") or row.get("instruction")
                if not instruction:
                    instruction = f"Edit {row['referring_prompt']} so the scene matches this description: {row['target_prompt']}"
                yield index, dict(id=str(row["id"]), source=read_image(row["image_path"], root),
                                  mask=read_image(row["target_mask"], root, "L"),
                                  distractor=read_image(row["distractor_mask"], root, "L"),
                                  instruction=instruction, src_caption=row["source_prompt"], tgt_caption=row["target_prompt"])
    else:
        path = args.magicbrush_captions or root / "data/magicbrush/global_description.json"
        captions = json.loads(path.read_text()) if path.is_file() else {}
        index = -1
        for path in sorted((root / "data/magicbrush/data").glob("test-*.parquet")):
            fields = ("source", "target", "instruction", "mask", "caption", "img_id", "turn_index")
            for _, row in parquet_rows(path, fields):
                index += 1
                if index % args.num_shards != args.shard_idx:
                    continue
                scene, turn = str(row["img_id"]), row["turn_index"]
                filename = f"{scene}-output{turn}.png"
                caption = row["caption"] or captions.get(scene, {}).get(filename)
                if not caption:
                    raise ValueError(f"Official MagicBrush target caption for {filename} is missing. "
                                     "Pass --magicbrush-captions global_description.json")
                yield index, dict(id=f"{scene}-{turn}", source=read_image(row["source"], path.parent),
                                  target=read_image(row["target"], path.parent), tgt_caption=caption,
                                  mask=read_image(row["mask"], path.parent, "L"), instruction=row["instruction"])


def masked_ssim(first, second, region):
    kernel = torch.arange(-5, 6, device=first.device).float()
    kernel = (-kernel.square() / 4.5).softmax(0)
    kernel = torch.outer(kernel, kernel)[None, None]
    def blur(value):
        channels = value.shape[1]
        return F.conv2d(value, kernel.expand(channels, 1, 11, 11), padding=5, groups=channels)
    mass = blur(region).clamp_min(1e-8)
    def moment(value):
        return blur(value * region) / mass
    mean1, mean2 = moment(first), moment(second)
    var1 = (moment(first.square()) - mean1.square()).clamp_min(0)
    var2 = (moment(second.square()) - mean2.square()).clamp_min(0)
    cov = moment(first * second) - mean1 * mean2
    score = ((2 * mean1 * mean2 + .01**2) * (2 * cov + .03**2)
             / ((mean1.square() + mean2.square() + .01**2) * (var1 + var2 + .03**2)))
    return (score.mean(1, keepdim=True) * region).sum().div(region.sum()).item()


class Metrics:
    def __init__(self, args, device):
        from transformers import CLIPModel, CLIPProcessor, ViTModel

        self.device = device
        magic = args.benchmark == "magicbrush_test"
        clip = args.clip_snapshot or snapshot(args.root, "openai/clip-vit-base-patch32" if magic
                                              else "openai/clip-vit-large-patch14")
        self.clip = CLIPModel.from_pretrained(clip, local_files_only=True).eval().to(device)
        self.proc = CLIPProcessor.from_pretrained(clip, local_files_only=True)
        self.dino = None
        if args.benchmark != "coco_32":
            path = args.dino_snapshot or snapshot(args.root, "facebook/dino-vits16" if magic
                                                   else "facebook/dino-vitb8")
            self.dino = ViTModel.from_pretrained(path, local_files_only=True,
                                                 add_pooling_layer=False).eval().to(device)
        self.dino_input = T.Compose([T.Resize(256 if magic else 224, interpolation=T.InterpolationMode.BICUBIC),
                                     T.CenterCrop(224), T.ToTensor(),
                                     T.Normalize((.485, .456, .406), (.229, .224, .225))])
        weights = args.root / "checkpoints/route1b_eval"
        net = alexnet(weights=None)
        net.load_state_dict(torch.load(weights / "alexnet-owt-7be5be79.pth", map_location="cpu", weights_only=True))
        self.features = net.features.eval().to(device)
        pretrained = torch.load(weights / "lpips_v0.1_alex.pth", weights_only=True, map_location="cpu")
        self.weights = [pretrained[f"lin{index}.model.1.weight"].to(device) for index in range(5)]

    def clip_img(self, images):
        batch = self.proc(images=images, return_tensors="pt").to(self.device)
        return F.normalize(self.clip.get_image_features(**batch).float(), dim=-1)

    def clip_text(self, texts):
        batch = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True,
                          max_length=77).to(self.device)
        return F.normalize(self.clip.get_text_features(**batch).float(), dim=-1)

    def roi(self, edit, ref, region, name, ssim=False):
        region = region.float()
        result = {f"{name}_{metric}": None for metric in (("psnr", "lpips", "ssim") if ssim else ("psnr", "lpips"))}
        if not region.any():
            return result
        mse = ((edit - ref).square().mean(1, keepdim=True) * region).sum() / region.sum()
        result[f"{name}_psnr"] = -10 * math.log10(max(mse.item(), 1e-12))
        if ssim:
            result[f"{name}_ssim"] = masked_ssim(edit, ref, region)
        value = torch.cat((edit, ref)) * region
        shift = value.new_tensor([-.030, -.088, -.188])[None, :, None, None]
        scale = value.new_tensor([.458, .448, .450])[None, :, None, None]
        value = (2 * value - 1 - shift) / scale
        distances = []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in (1, 4, 7, 9, 11):
                left, right = F.normalize(value, dim=1).chunk(2)
                distance = F.conv2d((left - right).square(), self.weights[len(distances)])
                mass = F.interpolate(region, size=distance.shape[-2:], mode="area")
                distances.append((distance * mass).sum() / mass.sum())
        result[f"{name}_lpips"] = sum(distances).item()
        return result

    def structure(self, source, edit):
        batch = torch.stack([to_tensor(image) for image in (source, edit)]).to(self.device) * 255
        batch = F.interpolate(batch, (224, 224), mode="bilinear", align_corners=False, antialias=True)
        batch = T.functional.normalize(batch, (.485, .456, .406), (.229, .224, .225))
        layer = self.dino.encoder.layer[-1]
        features = self.dino(batch, output_hidden_states=True).hidden_states[-2]
        keys = F.normalize(layer.attention.attention.key(layer.layernorm_before(features)), dim=-1)
        src, dst = keys @ keys.transpose(1, 2)
        return F.mse_loss(src, dst).item()

    def score(self, suite, row, edited, recon):
        image = row["source"]
        reference = row.get("target", image)
        size = reference.size
        edit = F.interpolate(edited.float(), size=size[::-1], mode="bilinear", align_corners=False)
        src = to_tensor(image.resize(size))[None].to(self.device)
        mask = row["mask"].resize(size, Image.Resampling.NEAREST)
        foreground = to_tensor(mask)[None].to(self.device) > 0
        background = ~foreground
        edited_image = to_pil_image(edited[0].float().cpu().clamp(0, 1))
        if suite == "magicbrush_test":
            target = to_tensor(reference)[None].to(self.device)
            native_edit = to_tensor(edited_image.resize(size))[None].to(self.device)
            dst, gt = self.clip_img([edited_image, reference])
            text = self.clip_text([row["tgt_caption"]])[0]
            dino_inputs = torch.stack([self.dino_input(pic) for pic in (edited_image, reference)]).to(self.device)
            dino_edit, dino_target = F.normalize(self.dino(dino_inputs).last_hidden_state[:, 0], dim=-1)
            return dict(l1=F.l1_loss(native_edit, target).item(), l2=F.mse_loss(native_edit, target).item(),
                        clip_i=(dst @ gt).item(), clip_t=(dst @ text).item(), dino=(dino_edit @ dino_target).item(),
                        **self.roi(edit, target, background, "bg_target"))
        output = to_pil_image(edit[0].float().cpu().clamp(0, 1))
        src_text, tgt_text = self.clip_text([row["src_caption"], row["tgt_caption"]])
        if suite.startswith("pie"):
            mask = mask.copy()
            ImageDraw.Draw(mask).rectangle((0, 0, size[0] - 1, size[1] - 1), outline=0)
        box = mask.getbbox()
        crop_clip = directional = None
        if box:
            src_crop, dst_crop = self.clip_img([image.crop(box), output.crop(box)])
            crop_clip = (dst_crop @ tgt_text).item()
            directional = F.cosine_similarity(dst_crop - src_crop, tgt_text - src_text, dim=0).item()
        if suite == "coco_32":
            distractor = to_tensor(row["distractor"].resize(size, Image.Resampling.NEAREST))[None].to(self.device) > 0
            return dict(target_dirclip=directional, **self.roi(edit, src, distractor, "distractor_source"),
                        **self.roi(edit, src, background & ~distractor, "bg_source"))
        background[..., (0, -1), :] = False
        background[..., :, (0, -1)] = False
        reconstructed = F.interpolate(recon.float(), size=size[::-1], mode="bilinear", align_corners=False)
        return dict(structure_distance=self.structure(image, output),
                    whole_clip_t=(self.clip_img([output])[0] @ tgt_text).item(),
                    crop_clip_t=crop_clip, dirclip=directional,
                    **self.roi(edit, src, background, "bg_source", True),
                    **self.roi(edit, reconstructed, background, "bg_recon", True))


def write_json(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def merge(directory, count, shards):
    rows, configs = [], []
    for index in range(shards):
        part = json.loads((directory / f"shard-{index:03d}-of-{shards:03d}.json").read_text())
        configs.append(part["config"])
        if [row["index"] for row in part["rows"]] != list(range(index, count, shards)):
            raise ValueError(f"Missing or misassigned records in shard {index}")
        rows.extend(part["rows"])
    if any(config != configs[0] for config in configs) or len({row["id"] for row in rows}) != count:
        raise ValueError("Mismatched shard configurations or duplicate scene IDs")
    rows.sort(key=lambda row: row["index"])
    scores = defaultdict(list)
    keys = sorted(rows[0]["metrics"])
    for row in rows:
        for key in keys:
            value = row["metrics"][key]
            if value is not None:
                scores[key].append(value)
    means = {key: sum(scores[key]) / len(scores[key]) if scores[key] else None for key in keys}
    write_json(directory / "summary.json", dict(config=configs[0], count=count, mean=means,
               valid_counts={key: len(scores[key]) for key in keys}))
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "mean", "valid_count"])
        writer.writerows((key, means[key], len(scores[key])) for key in keys)
    with (directory / "per_image.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "instruction", *keys])
        writer.writerows([row["id"], row["instruction"], *[row["metrics"][key] for key in keys]] for row in rows)
    for offset in range(0, count, 20):
        group = rows[offset:offset+20]
        sheet = Image.new("RGB", (4 * 320, math.ceil(len(group)/4) * 184), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(group):
            left, top = (index % 4) * 320, (index // 4) * 184
            for column, name in enumerate(("source", "edited")):
                with Image.open(directory / row[name]) as image:
                    sheet.paste(image.resize((160, 160)), (left + column * 160, top))
            draw.text((left, top + 162), row["id"], fill="black")
        sheet.save(directory / f"contact-{offset // 20:03d}.jpg", quality=90)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-snapshot", type=Path)
    parser.add_argument("--dino-snapshot", type=Path)
    parser.add_argument("--magicbrush-captions", type=Path)
    parser.add_argument("--num-shards", type=int, default=int(os.getenv("WORLD_SIZE", 1)))
    parser.add_argument("--shard-idx", type=int, default=int(os.getenv("RANK", 0)))
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=4.)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--solver", choices=("euler", "heun"), default="euler")
    parser.add_argument("--gate-mode", choices=("single_shot", "recursive", "off"), default="single_shot")
    parser.add_argument("--device", default=f"cuda:{os.getenv('LOCAL_RANK', 0)}")
    args = parser.parse_args()
    if not 0 <= args.shard_idx < args.num_shards:
        parser.error("Require 0 <= shard-idx < num-shards")
    count = benchmark_size(args)
    directory = args.output / args.benchmark
    if args.merge_only:
        merge(directory, count, args.num_shards)
        return
    if args.checkpoint is None:
        parser.error("Evaluation requires --checkpoint")
    device = torch.device(args.device)
    metrics = Metrics(args, device)
    saved = torch.load(args.checkpoint, mmap=True, weights_only=True, map_location="cpu")
    model = build_editor(args.root, saved["steer_mode"], device=device, gradient_checkpointing=False)
    load_trainable_state_dict(model, saved["state_dict"])
    if model.steer is not None:
        model.steer.text_layer = saved.get("text_layer", -1)
    del saved
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in ("device", "shard_idx", "output", "merge_only", "gate_mode")}
    if model.steer_mode in ("anchored_gated", "vanilla_gated"):
        config["gate_mode"] = args.gate_mode
    config.update(checkpoint_mtime_ns=args.checkpoint.stat().st_mtime_ns, steer_mode=model.steer_mode)
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in records(args):
        source = pixels(row["source"])[None].to(device)
        generator = torch.Generator(device=device).manual_seed(args.seed + index)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            z_src = model.encode(source)
            edit = model.sample_edit(instructions=[row["instruction"]], src_images=source, z_src=z_src,
                                     steps=args.steps, cfg=args.cfg, solver=args.solver,
                                     generator=generator, gate_mode=args.gate_mode)
            recon = model.decode(z_src) if args.benchmark.startswith("pie") else None
        values = metrics.score(args.benchmark, row, edit, recon)
        filenames = {"source": f"images/{index:05d}-source.png", "edited": f"images/{index:05d}-edited.png"}
        row["source"].save(directory / filenames["source"])
        to_pil_image(edit[0].float().cpu()).save(directory / filenames["edited"])
        rows.append(dict(index=index, id=row["id"], instruction=row["instruction"], metrics=values, **filenames))
    write_json(directory / f"shard-{args.shard_idx:03d}-of-{args.num_shards:03d}.json", dict(config=config, rows=rows))


if __name__ == "__main__":
    main()
