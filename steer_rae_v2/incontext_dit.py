"""Two spatially aligned token streams through the native LightningDiT blocks."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


MODES = ("unsteered", "vanilla_steer", "mask_only", "anchored_steer", "anchored_gated", "vanilla_gated")
GATED_MODES = ("anchored_gated", "vanilla_gated")


class AlignedRoPE(nn.Module):
    def __init__(self, native):
        super().__init__()
        for name in ("freqs_cos", "freqs_sin"):
            self.register_buffer(name, getattr(native, name).repeat(2, 1), persistent=False)

    def forward(self, tokens):
        even, odd = tokens[..., ::2], tokens[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
        return tokens * self.freqs_cos + rotated * self.freqs_sin


class InContextLightningDiT(nn.Module):
    """Initialize residual projections to zero. Source and target attend jointly from step zero."""

    def __init__(self, dit, steer_mode, gradient_checkpointing=True):
        super().__init__()
        if steer_mode not in MODES:
            raise ValueError(f"Unknown steer mode {steer_mode}")
        self.dit = dit
        self.steer_mode = steer_mode
        self.gradient_checkpointing = gradient_checkpointing
        self.rope = AlignedRoPE(dit.feat_rope)
        self.e_ctx = nn.Parameter(torch.zeros_like(dit.pos_embed))
        if steer_mode != "unsteered":
            width = 1 if steer_mode == "mask_only" else dit.in_channels
            for name in ("steer_x", "steer_c"):
                projection = nn.Linear(width, dit.hidden_size, bias=False).to(dit.pos_embed)
                nn.init.zeros_(projection.weight)
                setattr(self, name, projection)
        if steer_mode in GATED_MODES:
            gate_in = dit.in_channels + 1 + dit.hidden_size
            self.steer_gate = nn.Sequential(
                nn.Linear(gate_in, 256),
                nn.SiLU(),
                nn.Linear(256, 1),
            ).to(dit.pos_embed)
            nn.init.zeros_(self.steer_gate[2].weight)
            nn.init.constant_(self.steer_gate[2].bias, 1.0)

    def predict_gate(self, delta_z, y_edit):
        if self.steer_mode not in GATED_MODES:
            return None
        norm = torch.linalg.vector_norm(delta_z.float(), dim=-1, keepdim=True)
        feat = torch.cat((delta_z.float(), norm, y_edit.float()), dim=-1)
        logits = self.steer_gate(feat.to(self.steer_gate[0].weight.dtype)).float()
        side = int(logits.shape[1] ** 0.5)
        return torch.sigmoid(logits).transpose(1, 2).unflatten(-1, (side, side))

    def forward(self, x_t, t, x_src, y_edit, delta_z=None):
        backbone = self.dit
        target = backbone.x_embedder(x_t) + backbone.pos_embed.to(x_t.dtype)
        context = backbone.x_embedder(x_src) + backbone.pos_embed.to(x_src.dtype)
        context = context + self.e_ctx.to(context.dtype)
        cond_target = F.silu(backbone.t_embedder(t)[:, None] + y_edit)
        cond_context = backbone.t_embedder(torch.zeros_like(t))[:, None] + y_edit
        if self.steer_mode != "unsteered":
            if delta_z is None:
                raise ValueError("A steered context requires delta_z")
            steer = delta_z
            if self.steer_mode == "mask_only":
                steer = torch.linalg.vector_norm(steer.float(), dim=-1, keepdim=True)
            context = context + self.steer_x(steer.to(self.steer_x.weight.dtype)).to(context.dtype)
            cond_context = cond_context + self.steer_c(steer.to(self.steer_c.weight.dtype)).to(cond_context.dtype)
        tokens = torch.cat((target, context), dim=1)
        condition = torch.cat((cond_target, F.silu(cond_context)), dim=1)
        for block in backbone.dit_blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, condition, self.rope, use_reentrant=False)
            else:
                tokens = block(tokens, condition, self.rope)
        output = backbone.final_layer(tokens[:, :target.shape[1]], cond_target)
        return backbone.unpatchify(output)
