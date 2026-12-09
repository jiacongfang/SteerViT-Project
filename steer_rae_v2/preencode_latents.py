"""torchrun -m steer_rae_v2.preencode_latents --output /path/to/new/cache"""

import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import uuid

import numpy as np
import torch
import torch.distributed as dist

from .dataset_edit import heldout_hashes, image_hash, parquet_rows, pixels, read_image, resize_rgb
from .unified_editor import DEFAULT_ROOT, load_vision, native_tokens


def encode_batch(vision, records, device, tau):
    batch = torch.stack([pixels(row[key]) for key in ("source", "target") for row in records])
    source, target = native_tokens(vision, batch.to(device)).to("cpu", torch.bfloat16).chunk(2)
    for row, z_src, z_tgt in zip(records, source, target, strict=True):
        mask = row["mask"]
        if mask is None:
            bg = (z_tgt.float() - z_src.float()).norm(dim=-1) < tau
        else:
            from PIL import Image
            mask = mask.resize((224, 224), Image.Resampling.NEAREST)
            foreground = np.asarray(mask).reshape(16, 14, 16, 14).max(axis=(1, 3)) > 0
            bg = torch.from_numpy(~foreground.flatten())
        buffer = io.BytesIO()
        row["source"].save(buffer, format="PNG")
        yield {"z_src": z_src, "z_tgt": z_tgt, "bg_mask_16x16": bg, "png": buffer.getvalue(),
               "instruction": row["instruction"], "source_dataset": row["dataset"], "row_id": row["id"]}


def write_chunk(directory, name, split, rows):
    data = {key: torch.stack([row[key] for row in rows]) for key in ("z_src", "z_tgt", "bg_mask_16x16")}
    data.update({key: [row[key] for row in rows] for key in ("instruction", "source_dataset", "row_id")})
    packed = bytearray()
    offsets = [0]
    for row in rows:
        packed.extend(row["png"])
        offsets.append(len(packed))
    data.update(png_offsets=offsets, png_data=torch.frombuffer(packed, dtype=torch.uint8))
    torch.save(data, directory / (name + ".tmp"))
    (directory / (name + ".tmp")).replace(directory / name)
    return {"file": name, "count": len(rows), "split": split}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", choices=("magicbrush", "ultraedit"), nargs="+",
                        default=["magicbrush", "ultraedit"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--bg-tau", type=float, default=8.)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.chunk_size, args.batch_size) < 1 or args.bg_tau < 0:
        parser.error("Batch and chunk sizes must be positive, tau must be nonnegative")
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device(f"cuda:{os.getenv('LOCAL_RANK', 0)}" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    args.output.mkdir(parents=True, exist_ok=True)
    ids = [uuid.uuid4().hex if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(ids, src=0)
    run = ids[0]
    if (args.output / "index.json").exists():
        raise FileExistsError("Use a new output directory for this preprocessing run")
    files = []
    patterns = [("magicbrush", "train", "magicbrush/data/train-*.parquet"),
                ("magicbrush", "dev", "magicbrush/data/dev-*.parquet"),
                ("ultraedit", "train", "ultraedit_500k/data/FreeForm-*.parquet")]
    for dataset, split, pattern in patterns:
        if dataset in args.datasets:
            paths = sorted((args.root / "data").glob(pattern))
            if not paths:
                raise FileNotFoundError(f"No local {pattern}")
            files.extend((dataset, split, path) for path in paths)
    hashes = [heldout_hashes(args.root) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(hashes, src=0)
    excluded = hashes[0]
    vision = load_vision(args.root, torch.bfloat16 if device.type == "cuda" else torch.float32).to(device)
    entries, counts = [], Counter()
    with (args.output / f"{run}-exclusions-{rank}.jsonl").open("w") as log:
        for dataset, split, path in files[rank::world]:
            batch, chunk = [], []
            def flush():
                chunk.extend(encode_batch(vision, batch, device, args.bg_tau))
                batch.clear()
                while len(chunk) >= args.chunk_size:
                    name = f"{run}-{rank}-{len(entries)}.pt"
                    entries.append(write_chunk(args.output, name, split, chunk[:args.chunk_size]))
                    del chunk[:args.chunk_size]

            for key, record in parquet_rows(path):
                source = resize_rgb(read_image(record["source"], path.parent))
                digest = image_hash(source)
                if digest in excluded:
                    counts[excluded[digest]] += 1
                    log.write(json.dumps({"id": key, "sha256": digest, "benchmark": excluded[digest]}) + "\n")
                    continue
                mask = record["mask"]
                if not isinstance(record["instruction"], str) or not record["instruction"].strip():
                    raise ValueError(f"Empty edit instruction in {key}")
                batch.append(dict(id=key, dataset=dataset, instruction=record["instruction"], source=source,
                                  target=read_image(record["target"], path.parent),
                                  mask=read_image(mask, path.parent, "L") if mask else None))
                if len(batch) == args.batch_size:
                    flush()
            if batch:
                flush()
            if chunk:
                entries.append(write_chunk(args.output, f"{run}-{rank}-{len(entries)}.pt", split, chunk))
    result = [None] * world
    if world > 1:
        dist.all_gather_object(result, (entries, counts))
    else:
        result[0] = entries, counts
    if rank == 0:
        index = {"shards": [entry for shards, _ in result for entry in shards],
                 "exclusions": dict(sum((counter for _, counter in result), Counter())),
                 "inputs": [str(path) for _, _, path in files], "bg_tau": args.bg_tau}
        temp = args.output / f"index-{run}.tmp"
        temp.write_text(json.dumps(index))
        os.link(temp, args.output / "index.json")
        temp.unlink()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
