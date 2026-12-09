"""Run 'reference' as a script in envs/scale_rae and 'verify' as a module in envs/steervit."""

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from huggingface_hub import hf_hub_download
from PIL import Image
import torch
import transformers


ROOT = Path(__file__).resolve().parents[1]
SCALE = ROOT / "third_party" / "Scale-RAE"
VISION_ID = "google/siglip2-so400m-patch14-224"
DECODER_ID = "nyu-visionx/siglip2_decoder"


def rms(x):
    return x.square().mean().sqrt().item()


def reference(images):
    sys.path.insert(0, str(SCALE))
    from scale_rae.model.multimodal_encoder.siglip_encoder import SiglipVisionTower

    tower = SiglipVisionTower(
        f"{VISION_ID}-interp256", SimpleNamespace(mm_vision_select_layer=-1),
    ).cuda().eval()
    pixels = tower.image_processor(images, return_tensors="pt").pixel_values
    features = tower(pixels.cuda()).cpu()
    return {
        "pixels": pixels,
        "features": features,
        "reference_transformers": transformers.__version__,
    }


def load_decoder():
    # Load the upstream decoder package without importing the unrelated Qwen stack.
    path = SCALE / "scale_rae" / "model" / "multimodal_decoder" / "__init__.py"
    spec = importlib.util.spec_from_file_location("scale_rae_decoder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    config_path = hf_hub_download(DECODER_ID, "config.json", local_files_only=True)
    weights = hf_hub_download(DECODER_ID, "model.pt", local_files_only=True)
    config = transformers.AutoConfig.from_pretrained(config_path)
    # The upstream decoder predates Transformers' change to the default backend.
    config._attn_implementation = "eager"
    decoder = module.GeneralDecoder(config, num_patches=256)
    decoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return decoder.cuda().eval()


def verify(images, stock):
    from .model import SteerSigLIP2SO400M

    model = SteerSigLIP2SO400M().cuda().eval()
    transform = model.get_transforms()
    pixels = torch.stack([transform(image) for image in images]).cuda()
    prompts = ["the main subject", "the object in front"] * 8
    native = stock["features"].cuda()
    bypass = model(pixels)
    at_init = model(pixels, prompts)
    for layer in model.gated_cross_attn.values():
        layer.attn_gate.fill_(0.15)
    active = model(pixels, prompts)
    zero = model(pixels, prompts, gate_factor=0.0)
    assert native.shape == bypass.shape == zero.shape == (16, 256, 1152)
    assert torch.equal(zero, bypass)
    assert rms(active - bypass) > 1e-5
    del model
    gc.collect()
    torch.cuda.empty_cache()

    decoder = load_decoder()

    def decode(features):
        prefix = features.new_zeros(features.shape[0], 1, features.shape[-1])
        output = decoder(torch.cat([prefix, features], dim=1), drop_cls_token=True)
        return decoder.unpatchify(output.logits) * 0.5 + 0.5

    native_rgb = decode(native)
    bypass_rgb = decode(bypass)
    zero_rgb = decode(zero)
    assert native_rgb.shape == bypass_rgb.shape == (16, 3, 224, 224)
    rgb_target = stock["pixels"].cuda() * 0.5 + 0.5
    psnr = -10 * (native_rgb.clamp(0, 1) - rgb_target).square().flatten(1).mean(1).log10()
    metrics = {
        "feature_shape": list(native.shape),
        "decoded_shape": list(native_rgb.shape),
        "pixel_rms": rms(pixels - stock["pixels"].cuda()),
        "bypass_relative_feature_rms": rms(bypass - native) / rms(native),
        "prompt_gate_zero_relative_feature_rms": rms(zero - native) / rms(native),
        "prompt_init_relative_feature_rms": rms(at_init - native) / rms(native),
        "prompt_open_gate_feature_rms_vs_bypass": rms(active - bypass),
        "bypass_decoded_rgb_rms": rms(bypass_rgb - native_rgb),
        "prompt_gate_zero_decoded_rgb_rms": rms(zero_rgb - native_rgb),
        "native_mean_psnr_db": psnr.mean().item(),
        "native_per_image_psnr_db": psnr.tolist(),
        "reference_transformers": stock["reference_transformers"],
        "verification_transformers": transformers.__version__,
        "decoder_repo": DECODER_ID,
    }
    for name, value in metrics.items():
        if "relative_feature_rms" in name or "decoded_rgb_rms" in name:
            assert value < 1e-5, (name, value)
    return metrics


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "verify"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU.")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = sorted((ROOT / "data" / "coco" / "val2014").glob("*.jpg"))[:16]
    assert len(paths) == 16
    images = [Image.open(path).convert("RGB") for path in paths]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    handoff = args.output_dir / "identity_reference.pt"
    if args.mode == "reference":
        torch.save(reference(images), handoff)
    else:
        metrics = verify(images, torch.load(handoff, weights_only=True))
        metrics["images"] = [path.name for path in paths]
        result = json.dumps(metrics, indent=2, allow_nan=False)
        (args.output_dir / "test_a.json").write_text(result + "\n")
        print(result, flush=True)
        handoff.unlink()


if __name__ == "__main__":
    main()
