"""Single-Qwen query conditioning, native latent rectified flow and RGB decoding."""

import math
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .incontext_dit import InContextLightningDiT
from .lora import inject_lora


DEFAULT_ROOT = Path(os.getenv("STEER_RAE_ROOT", os.getenv("VL_SHARED_ROOT", Path(__file__).resolve().parents[1])))
MODEL_REV = "4acb95128e7cd50fd5730e5e8127abb07fe334b9"
DECODER_REV = "4a728df72b21ff7ec1d81b4235047c1731b0edae"
VISION_ID = "google/siglip2-so400m-patch14-224"


def snapshot(root, repo, revision=None):
    directory = Path(root) / "hf_cache/hub" / ("models--" + repo.replace("/", "--"))
    if revision is None:
        revision = (directory / "refs/main").read_text().strip()
    path = directory / "snapshots" / revision
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def setup_upstream(root):
    source = Path(root) / "third_party/Scale-RAE"
    if not (source / "scale_rae").is_dir():
        raise FileNotFoundError(source)
    for directory in (source, Path(__file__).resolve().parents[1] / "SteerViT/src"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))


def load_vision(root, dtype=torch.float32):
    from transformers import SiglipVisionModel

    return SiglipVisionModel.from_pretrained(
        snapshot(root, VISION_ID), local_files_only=True, torch_dtype=dtype
    ).eval().requires_grad_(False)


@torch.no_grad()
def native_tokens(vision, images):
    tower = vision.vision_model
    hidden = tower.embeddings(images.to(tower.embeddings.patch_embedding.weight.dtype))
    hidden = tower.encoder(inputs_embeds=hidden, return_dict=True).last_hidden_state
    return F.layer_norm(hidden, (hidden.shape[-1],), eps=1e-6)


def rf_pair(clean, noise, times):
    weight = times.reshape(-1, 1, 1, 1)
    return (1 - weight) * clean + weight * noise, noise - clean


def shift_time(time, ratio):
    return ratio * time / (1 + (ratio - 1) * time)


def to_grid(tokens):
    side = math.isqrt(tokens.shape[1])
    return tokens.transpose(1, 2).unflatten(-1, (side, side))


def cfg_dropout(condition, delta, source, null, draws, p_txt_drop, p_both_drop):
    if min(p_txt_drop, p_both_drop) < 0 or p_txt_drop + p_both_drop > 1:
        raise ValueError("CFG category probabilities must sum to at most one")
    drop_source = draws < p_both_drop
    drop_text = draws < p_both_drop + p_txt_drop
    return (
        torch.where(drop_text[:, None, None], null.to(condition), condition),
        None if delta is None else delta.masked_fill(drop_text[:, None, None], 0),
        source.masked_fill(drop_source[:, None, None, None], 0),
    )


class SteerRAEv2Model(nn.Module):
    """Accept SigLIP pixel tensors in [-1, 1] and pre-projector [B,256,1152] tokens."""

    def __init__(self, qwen, tokenizer, head_projector, dit, decoder, vision=None, steer=None,
                 data_mean=0., data_std=1., time_ratio=1.):
        super().__init__()
        self.qwen = qwen
        self.tokenizer = tokenizer
        self.head_projector = head_projector
        self.denoiser = dit
        self.decoder = decoder
        self.vision = vision
        self.steer = steer
        self.register_buffer("data_mean", torch.as_tensor(data_mean).float())
        self.register_buffer("data_std", torch.as_tensor(data_std).float())
        self.time_ratio = time_ratio

    @property
    def steer_mode(self):
        return self.denoiser.steer_mode

    def train(self, mode=True):
        super().train(mode)
        if self.vision is not None:
            self.vision.eval()
        self.decoder.eval()
        return self

    def encode(self, images):
        vision = self.vision if self.vision is not None else self.steer.vision_model
        return native_tokens(vision, images)

    def decode(self, tokens):
        with torch.autocast(tokens.device.type, enabled=False):
            tokens = F.layer_norm(tokens.float(), (tokens.shape[-1],), eps=1e-6)
            prefix = torch.zeros_like(tokens[:, :1])
            return self.decoder(torch.cat((prefix, tokens), dim=1)).float().clamp(0, 1)

    def text_hidden(self, instructions, device):
        with torch.no_grad():
            batch = self.tokenizer(list(instructions), padding=True, truncation=True,
                                   max_length=128, return_tensors="pt").to(device)
            layer = getattr(self.steer, "text_layer", -1)
            output = self.qwen(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                               position_ids=(batch.attention_mask.cumsum(-1) - 1).clamp_min(0),
                               output_hidden_states=layer != -1, use_cache=False, return_dict=True)
            hidden = output.last_hidden_state if layer == -1 else output.hidden_states[layer]
        return hidden, batch.attention_mask.bool()

    def query_condition(self, image_tokens, instructions):
        from scale_rae.constants import IMAGE_TOKEN_INDEX
        from scale_rae.conversation import conv_templates
        from scale_rae.mm_utils import tokenizer_image_token

        visual = self.qwen.mm_projector(image_tokens.to(next(self.qwen.mm_projector.parameters()).dtype))
        start = self.tokenizer.convert_tokens_to_ids("<im_start>")
        device = visual.device
        sequences = []
        for instruction, patches in zip(instructions, visual, strict=True):
            conv = conv_templates["qwen_2"].copy()
            conv.append_message(conv.roles[0], "<im_start><image><im_end>\n" + instruction)
            conv.append_message(conv.roles[1], None)
            ids = tokenizer_image_token(conv.get_prompt(), self.tokenizer)
            if ids.count(IMAGE_TOKEN_INDEX) != 1:
                raise ValueError("An edit prompt must contain exactly one source image placeholder")
            index = ids.index(IMAGE_TOKEN_INDEX)
            prefix = self.qwen.embed_tokens(torch.tensor(ids[:index], device=device))
            suffix = self.qwen.embed_tokens(torch.tensor([*ids[index+1:], start], device=device))
            sequences.append(torch.cat((prefix, patches.to(prefix), suffix, self.qwen.latent_queries.to(prefix))))
        embeds = pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([len(seq) for seq in sequences], device=device)
        positions = torch.arange(embeds.shape[1], device=device)
        mask = positions[None] < lengths[:, None]
        hidden = self.qwen(inputs_embeds=embeds, attention_mask=mask, use_cache=False,
                           return_dict=True).last_hidden_state
        count = self.qwen.latent_queries.shape[0]
        indices = lengths[:, None] - count + torch.arange(count, device=device)
        queries = hidden[torch.arange(len(sequences), device=device)[:, None], indices]
        return self.head_projector(queries.to(self.head_projector.weight.dtype))

    def conditions(self, src_images, z_src, instructions):
        if z_src is None and src_images is None:
            raise ValueError("Provide source pixels or pre-encoded source tokens")
        count = z_src.shape[0] if z_src is not None else src_images.shape[0]
        if isinstance(instructions, str) or len(instructions) != count:
            raise ValueError("Provide one edit instruction per source")
        if src_images is not None and src_images.shape[0] != count:
            raise ValueError("Source pixels and cached latents have different batch sizes")
        if self.steer_mode == "unsteered":
            source = self.encode(src_images) if z_src is None else z_src
            return source, self.query_condition(source, instructions), None
        if src_images is None:
            raise ValueError("Steered edits require source pixels")
        hidden, mask = self.text_hidden(instructions, src_images.device)
        out = self.steer.forward_from_text_embeds(
            src_images, hidden, mask, return_segmentation_logits=False,
            return_features=True, return_dict=z_src is None
        )
        source = out["z0"] if z_src is None else z_src
        steered = out["z1"] if isinstance(out, dict) else out
        delta = steered.float() - source.float()
        visual = source if self.steer_mode in ("mask_only", "anchored_gated", "vanilla_gated") else steered
        return source, self.query_condition(visual, instructions), delta

    def compute_loss(self, *, z_tgt, instructions, src_images=None, z_src=None, bg_patch_mask=None,
                     bg_reg_weight=0., bg_tau=8., p_txt_drop=.10, p_both_drop=.05):
        source, condition, delta = self.conditions(src_images, z_src, instructions)
        clean = to_grid((z_tgt.float() - self.data_mean) / self.data_std)
        context = to_grid((source.float() - self.data_mean) / self.data_std)
        time = shift_time(torch.randn(clean.shape[0], device=clean.device).sigmoid(), self.time_ratio)
        noisy, velocity = rf_pair(clean, torch.randn_like(clean), time)
        anchor = clean.new_zeros(())
        if bg_patch_mask is None and (bg_reg_weight or self.steer_mode in ("anchored_gated", "vanilla_gated")):
            bg_patch_mask = (z_tgt.float() - source.float()).norm(dim=-1) < bg_tau
        if bg_reg_weight and self.steer_mode in ("mask_only", "anchored_steer", "anchored_gated"):
            anchor = (delta.square().mean(-1) * bg_patch_mask).sum() / bg_patch_mask.sum().clamp_min(1)
        gate = self.denoiser.predict_gate(delta, condition) if self.steer_mode in ("anchored_gated", "vanilla_gated") else None
        if self.training:
            draws = torch.rand(clean.shape[0], device=clean.device)
            condition, delta, context = cfg_dropout(condition, delta, context, self.null_condition,
                                                    draws, p_txt_drop, p_both_drop)
        predicted = self.velocity(noisy, time, context, condition, delta)
        loss = F.mse_loss(predicted.float(), velocity) + bg_reg_weight * anchor
        if gate is not None:
            # Trainable end-to-end residual copy-vs-edit gate in x0 space (division-free for all t).
            x0_dit = noisy.float() - time.reshape(-1, 1, 1, 1) * predicted.float()
            clean_ctx = to_grid((source.float() - self.data_mean) / self.data_std)
            x0_gated = (1.0 - gate) * clean_ctx + gate * x0_dit
            gate_bg = (gate.flatten(1) * bg_patch_mask.float()).sum() / bg_patch_mask.float().sum().clamp_min(1)
            loss = loss + 0.5 * F.mse_loss(x0_gated, clean.float()) + 0.05 * gate_bg
        return loss

    forward = compute_loss

    @property
    def null_condition(self):
        return self.denoiser.dit.y_embedder.dropout_embedding.view(1, 1, -1)

    def velocity(self, noisy, time, context, condition, delta):
        dtype = self.denoiser.dit.pos_embed.dtype
        return self.denoiser(noisy.to(dtype), time.to(dtype), context.to(dtype), condition.to(dtype), delta)

    @torch.no_grad()
    def sample_edit(self, *, instructions, src_images=None, z_src=None, steps=30, cfg=4.,
                    solver="euler", shifted=True, generator=None, gate_mode="single_shot"):
        if steps < 1 or solver not in ("euler", "heun"):
            raise ValueError("Select Euler or Heun and at least one integration step")
        if gate_mode not in ("single_shot", "recursive", "off"):
            raise ValueError(f"Unknown gate_mode {gate_mode}")
        source, condition, delta = self.conditions(src_images, z_src, instructions)
        context = to_grid((source.float() - self.data_mean) / self.data_std)
        state = torch.randn(context.shape, generator=generator, device=context.device)
        times = torch.linspace(1, 0, steps + 1, device=context.device)
        if shifted:
            times = shift_time(times, self.time_ratio)

        def velocity(value, time):
            time = time.expand(value.shape[0])
            cond = self.velocity(value, time, context, condition, delta).float()
            if cfg == 1:
                return cond
            null = self.null_condition.expand_as(condition)
            uncond = self.velocity(value, time, context, null,
                                   None if delta is None else torch.zeros_like(delta)).float()
            return uncond + cfg * (cond - uncond)

        is_gated = self.steer_mode in ("anchored_gated", "vanilla_gated") and gate_mode != "off"
        gate = self.denoiser.predict_gate(delta, condition).float() if is_gated else None
        for start, end in zip(times[:-1], times[1:]):
            step = end - start
            first = velocity(state, start)
            if gate is not None and gate_mode == "recursive":
                x0_dit = state - start * first
                x0_gated = (1.0 - gate) * context.float() + gate * x0_dit
                ratio = end / max(float(start), 1e-6)
                proposal = ratio * state + (1.0 - ratio) * x0_gated
            else:
                proposal = state + step * first
                if solver == "heun":
                    proposal = state + step * .5 * (first + velocity(proposal, end))
            state = proposal
        if gate is not None and gate_mode == "single_shot":
            state = (1.0 - gate) * context.float() + gate * state
        return self.decode(state.flatten(2).transpose(1, 2) * self.data_std + self.data_mean)


def build_editor(root=DEFAULT_ROOT, steer_mode="unsteered", stage1_ckpt=None, device="cpu",
                 dtype=torch.bfloat16, gradient_checkpointing=True):
    setup_upstream(root)
    from scale_rae.model.language_model.scale_rae_qwen2 import ScaleRAEQwenForCausalLM
    from scale_rae.model.multimodal_decoder import MultimodalDecoder
    from transformers import AutoTokenizer

    path = snapshot(root, "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B", MODEL_REV)
    decoder_path = snapshot(root, "nyu-visionx/siglip2_decoder", DECODER_REV)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
    release = ScaleRAEQwenForCausalLM.from_pretrained(path, local_files_only=True,
                                                     torch_dtype=None).to(dtype).requires_grad_(False)
    qwen = release.get_model()
    head = release.diff_head
    inject_lora(qwen.layers, ("q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"), 32, 64)
    inject_lora(head.model, ("attn.qkv", "attn.proj", "mlp.w12", "mlp.w3", "adaLN_modulation.1"), 64, 128)
    if gradient_checkpointing:
        qwen.enable_input_require_grads()
        qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    qwen.mm_projector.requires_grad_(True)
    qwen.latent_queries.requires_grad_(True)
    release.diff_head_projector.requires_grad_(True)
    dit = InContextLightningDiT(head.model, steer_mode, gradient_checkpointing)
    vision_path = snapshot(root, VISION_ID)
    decoder = MultimodalDecoder(str(vision_path), str(decoder_path / "config.json"), 256,
                                True, str(decoder_path / "model.pt")).requires_grad_(False)
    decoder.image_mean = decoder.image_mean.to(device)
    decoder.image_std = decoder.image_std.to(device)
    vision = steer = None
    if steer_mode == "unsteered":
        vision = load_vision(root, dtype)
    else:
        from .qwen_steer import QwenSteerSigLIP2
        use_token_gate = steer_mode not in ("vanilla_steer", "vanilla_gated")
        steer = QwenSteerSigLIP2(token_gate=use_token_gate, frozen_dtype=dtype,
                                 shared_root=root, tokenizer=tokenizer, text_backbone=nn.Identity())
        if stage1_ckpt:
            saved = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
            if "token_gate" in saved and saved["token_gate"] != use_token_gate:
                raise ValueError("Stage-1 checkpoint token gate differs from the selected ablation")
            steer.load_trainable_state_dict(saved.get("state_dict", saved))
            steer.text_layer = saved.get("text_layer", -1)
        # lin_seg_head is Stage-1 only; freeze it so all Stage-2 trainable params receive grads cleanly.
        steer.lin_seg_head.requires_grad_(False)
    model = SteerRAEv2Model(qwen, tokenizer, release.diff_head_projector, dit, decoder, vision, steer,
                            getattr(head, "data_mean", 0.), getattr(head, "data_std", 1.),
                            1 / head.train_flow.size_ratio)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return model.to(device).eval()
