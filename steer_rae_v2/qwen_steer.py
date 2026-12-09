"""Steer Scale-RAE's frozen SigLIP2 features with its own Qwen2 backbone."""

import json
import os
from pathlib import Path

from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import transforms as T
from transformers import AutoTokenizer, Qwen2Config, Qwen2Model, SiglipVisionModel

from steervit.crossattention import GatedCrossAttention
from steervit.model import Connector


DEFAULT_SHARED_ROOT = Path(os.getenv("STEER_RAE_ROOT", Path(__file__).resolve().parents[1]))
VISION_ID = "google/siglip2-so400m-patch14-224"
QWEN_ID = "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B"
QWEN_REVISION = "4acb95128e7cd50fd5730e5e8127abb07fe334b9"
MAX_TEXT_LENGTH = 128


def _snapshot(repo_id, shared_root, *, revision=None):
    root = DEFAULT_SHARED_ROOT if shared_root is None else Path(shared_root).expanduser()
    offline = os.getenv("HF_HUB_OFFLINE", "0") == "1"
    return Path(snapshot_download(
        repo_id, revision=revision, cache_dir=root / "hf_cache" / "hub", local_files_only=offline,
    ))


def _load_qwen_backbone(snapshot, dtype, attn_implementation):
    config_data = json.loads((snapshot / "config.json").read_text())
    config_data.pop("model_type", None)
    config = Qwen2Config.from_dict(config_data)
    # Leave the nonpersistent rotary buffers initialized on CPU in Transformers 4.37.
    with init_empty_weights(include_buffers=False):
        backbone = Qwen2Model._from_config(config, attn_implementation=attn_implementation)

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = {}
    for key, filename in index["weight_map"].items():
        if key in {"model.embed_tokens.weight", "model.norm.weight"} or key.startswith("model.layers."):
            shards.setdefault(filename, []).append(key)
    weights = {}
    for filename, keys in shards.items():
        with safe_open(snapshot / filename, framework="pt", device="cpu") as shard:
            for key in keys:
                weights[key.removeprefix("model.")] = shard.get_tensor(key).to(dtype=dtype)
    backbone.load_state_dict(weights, strict=True, assign=True)
    return backbone


class _SteeringAttention(GatedCrossAttention):
    def __init__(self, layer, dim, token_gate):
        super().__init__(layer, dim, ff_mult=2, use_ffn=False, head_dim=72, num_heads=16)
        self.token_gate = nn.Linear(dim, 1) if token_gate else None
        if self.token_gate is not None:
            nn.init.zeros_(self.token_gate.weight)
            nn.init.zeros_(self.token_gate.bias)

    def forward(self, x, text_features, attention_mask, gate_factor):
        gate = (self.attn_gate * gate_factor).tanh()
        if self.token_gate is not None:
            token_input = self.cross_attn.norm(x).to(self.token_gate.weight.dtype)
            gate = gate * (2 * self.token_gate(token_input).sigmoid())
        update = self.cross_attn(
            x.to(self.cross_attn.to_q.weight.dtype), text_features, attn_mask=attention_mask,
        )
        return x + (gate * update).to(x.dtype)


class QwenSteerSigLIP2(nn.Module):
    image_size = (224, 224)
    patch_size = 14
    num_img_tokens = 256
    num_prefix_tokens = 0
    feature_dim = 1152
    text_dim = 1536
    steering_layers = tuple(range(1, 27, 2))

    def __init__(self, token_gate: bool = True, *, vision_model=None, text_backbone=None,
                 tokenizer=None, shared_root=None, frozen_dtype=torch.float32,
                 attn_implementation="eager", text_layer: int = -1):
        super().__init__()
        self.token_gate = token_gate
        self.text_layer = text_layer
        if vision_model is None:
            vision_attn = attn_implementation
            if vision_attn == "sdpa" and not SiglipVisionModel._supports_sdpa:
                vision_attn = "eager"  # SigLIP in Transformers 4.37 only supports eager attention.
            vision_model = SiglipVisionModel.from_pretrained(
                _snapshot(VISION_ID, shared_root), local_files_only=True,
                torch_dtype=frozen_dtype, attn_implementation=vision_attn, low_cpu_mem_usage=True,
            )
        if text_backbone is None or tokenizer is None:
            snapshot = _snapshot(QWEN_ID, shared_root, revision=QWEN_REVISION)
            if text_backbone is None:
                text_backbone = _load_qwen_backbone(snapshot, frozen_dtype, attn_implementation)
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("The tokenizer needs a padding or EOS token.")
            tokenizer.pad_token = tokenizer.eos_token
        self.vision_model = vision_model.requires_grad_(False).eval()
        self.text_backbone = text_backbone.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.gated_cross_attn = nn.ModuleDict({
            str(layer): _SteeringAttention(layer, self.feature_dim, token_gate)
            for layer in self.steering_layers
        })
        self.connector = Connector(self.text_dim, self.feature_dim)
        self.lin_seg_head = nn.Linear(self.feature_dim, 1)
        nn.init.zeros_(self.lin_seg_head.weight)
        nn.init.zeros_(self.lin_seg_head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.vision_model.eval()
        self.text_backbone.eval()
        return self

    @classmethod
    def get_transforms(cls):
        return T.Compose([
            T.Resize(cls.image_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    @torch.no_grad()
    def encode_text(self, texts, device) -> tuple[Tensor, Tensor]:
        """Return L2-normalized Qwen states and a mask where True denotes a text token."""
        if isinstance(texts, str):
            raise ValueError("Pass a sequence of prompts.")
        tokens = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=MAX_TEXT_LENGTH,
            return_attention_mask=True, return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(device)
        mask = tokens["attention_mask"].to(device).bool()
        if input_ids.shape[1] == 0:
            input_ids = input_ids.new_full((input_ids.shape[0], 1), self.tokenizer.pad_token_id)
            mask = torch.zeros_like(input_ids, dtype=torch.bool)
        position_ids = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        output = self.text_backbone(
            input_ids=input_ids, attention_mask=mask.long(), position_ids=position_ids,
            use_cache=False, output_hidden_states=True, return_dict=True,
        )
        hidden = F.normalize(output.hidden_states[self.text_layer].float(), dim=-1)
        return hidden, mask

    def _vision_input(self, images):
        tower = self.vision_model.vision_model
        parameter = next(tower.embeddings.parameters(), None)
        dtype = parameter.dtype if parameter is not None else getattr(self.vision_model, "dtype", images.dtype)
        return tower, tower.embeddings(images.to(dtype=dtype))

    def _native_features(self, images):
        tower, x = self._vision_input(images)
        x = tower.encoder(inputs_embeds=x, return_dict=True).last_hidden_state
        # The encoder output is hidden_states[-1], before SigLIP's affine post-layernorm.
        return F.layer_norm(x, (self.feature_dim,), eps=1e-6)

    def _outputs(self, features, return_segmentation_logits, return_features, return_dict, z0=None):
        logits = None
        if return_dict or return_segmentation_logits:
            logits = self.lin_seg_head(features.to(self.lin_seg_head.weight.dtype)).squeeze(-1)
        if return_dict:
            return {
                "z0": z0, "z1": features, "delta_z": None if z0 is None else features - z0,
                "seg_logits": logits,
            }
        if return_segmentation_logits:
            return (logits, features) if return_features else logits
        return features

    def forward_from_text_embeds(self, images, text_hidden, text_attn_mask, *, gate_factor=1.0,
                                 return_segmentation_logits=False, return_features=False,
                                 return_dict=False):
        """Steer using precomputed Qwen states with a True-for-token mask."""
        if gate_factor == 0.0:
            return self._outputs(self._native_features(images), return_segmentation_logits,
                                 return_features, return_dict)
        if (text_hidden.ndim != 3 or text_hidden.shape[0] != images.shape[0]
                or text_hidden.shape[-1] != self.text_dim
                or text_attn_mask.shape != text_hidden.shape[:2]):
            raise ValueError(f"Expected text states [B, L, {self.text_dim}] and a mask [B, L].")
        tower, x = self._vision_input(images)
        mask = text_attn_mask.to(device=x.device, dtype=torch.bool)
        hidden = text_hidden.to(device=x.device, dtype=torch.float32).masked_fill(~mask[..., None], 0)
        hidden = F.normalize(hidden, dim=-1).to(self.connector.mlp[0].weight.dtype)
        text_features = self.connector(hidden)
        # SteerViT drops the image-token prefix of this mask before cross-attention.
        attention_mask = F.pad(mask, (x.shape[1], 0), value=True)
        for index, layer in enumerate(tower.encoder.layers):
            if index in self.steering_layers:
                x = self.gated_cross_attn[str(index)](x, text_features, attention_mask, gate_factor)
            x = layer(x, attention_mask=None)
            if isinstance(x, tuple):
                x = x[0]
        features = F.layer_norm(x, (self.feature_dim,), eps=1e-6)
        z0 = None
        if return_dict:
            with torch.no_grad():
                z0 = self._native_features(images)
        return self._outputs(features, return_segmentation_logits, return_features, return_dict, z0)

    def forward(self, images, texts=None, gate_factor=1.0, return_segmentation_logits=False,
                return_features=False, return_dict=False):
        if texts is None or gate_factor == 0.0:
            return self._outputs(self._native_features(images), return_segmentation_logits,
                                 return_features, return_dict)
        if isinstance(texts, str) or len(texts) != images.shape[0]:
            raise ValueError("Pass one prompt per image.")
        text_hidden, mask = self.encode_text(texts, images.device)
        return self.forward_from_text_embeds(
            images, text_hidden, mask, gate_factor=gate_factor,
            return_segmentation_logits=return_segmentation_logits, return_features=return_features,
            return_dict=return_dict,
        )

    def trainable_state_dict(self):
        return {name: parameter.detach() for name, parameter in self.named_parameters()
                if parameter.requires_grad}

    def load_trainable_state_dict(self, state_dict):
        expected = self.trainable_state_dict().keys()
        if state_dict.keys() != expected:
            raise ValueError(
                f"Checkpoint trainable keys differ. Missing {sorted(expected - state_dict.keys())}, "
                f"unexpected {sorted(state_dict.keys() - expected)}."
            )
        self.load_state_dict(state_dict, strict=False)

    @classmethod
    def from_pretrained(cls, checkpoint_path, device=None, **kwargs):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        kwargs.setdefault("token_gate", checkpoint["token_gate"])
        kwargs.setdefault("text_layer", checkpoint.get("text_layer", -1))
        model = cls(**kwargs)
        model.load_trainable_state_dict(checkpoint["state_dict"])
        return model.eval().to(device)
