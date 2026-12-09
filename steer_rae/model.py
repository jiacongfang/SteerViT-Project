"""SteerViT adapters on Scale-RAE's native SigLIP2 decoder features."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from transformers import RobertaModel, RobertaTokenizer, SiglipVisionModel

from steervit.crossattention import GatedCrossAttention
from steervit.model import Connector


VISION_ID = "google/siglip2-so400m-patch14-224"
TEXT_ID = "roberta-large"
PIXEL_MEAN = PIXEL_STD = (0.5, 0.5, 0.5)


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
            gate = gate * (2 * self.token_gate(self.cross_attn.norm(x)).sigmoid())
        update = self.cross_attn(x, text_features, attn_mask=attention_mask)
        return x + (gate * update).to(x.dtype)


class SteerSigLIP2SO400M(nn.Module):
    image_size = (224, 224)
    patch_size = 14
    num_img_tokens = 256
    num_prefix_tokens = 0
    feature_dim = 1152
    steering_layers = tuple(range(1, 27, 2))

    def __init__(self, token_gate=False, *, frozen_dtype=torch.float32,
                 attn_implementation="eager"):
        super().__init__()
        self.token_gate = token_gate
        self.vision_model = SiglipVisionModel.from_pretrained(
            VISION_ID, local_files_only=True, torch_dtype=frozen_dtype,
            attn_implementation=attn_implementation,
        ).requires_grad_(False).eval()
        self.tokenizer = RobertaTokenizer.from_pretrained(TEXT_ID, local_files_only=True)
        self.text_model = RobertaModel.from_pretrained(
            TEXT_ID, local_files_only=True, torch_dtype=frozen_dtype, add_pooling_layer=False,
        ).requires_grad_(False).eval()
        self.gated_cross_attn = nn.ModuleDict({
            str(i): _SteeringAttention(i, self.feature_dim, token_gate)
            for i in self.steering_layers
        })
        self.connector = Connector(1024, self.feature_dim)
        self.lin_seg_head = nn.Linear(self.feature_dim, 1)
        nn.init.zeros_(self.lin_seg_head.weight)
        nn.init.zeros_(self.lin_seg_head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.vision_model.eval()
        self.text_model.eval()
        return self

    @classmethod
    def from_pretrained(cls, checkpoint_path, device=None, **kwargs):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = cls(token_gate=checkpoint["token_gate"], **kwargs)
        model.load_trainable_state_dict(checkpoint["state_dict"])
        return model.eval().to(device)

    def load_trainable_state_dict(self, state_dict):
        expected = {name for name, p in self.named_parameters() if p.requires_grad}
        if state_dict.keys() != expected:
            raise ValueError(
                f"Checkpoint trainable keys differ. Missing {expected - state_dict.keys()}, "
                f"unexpected {state_dict.keys() - expected}."
            )
        self.load_state_dict(state_dict, strict=False)

    @classmethod
    def get_transforms(cls):
        return T.Compose([
            T.Resize(cls.image_size, interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(PIXEL_MEAN, PIXEL_STD),
        ])

    def _text_features(self, texts, device):
        tokens = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=512, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            features = F.normalize(self.text_model(**tokens).last_hidden_state, dim=-1)
        mask = F.pad(tokens.attention_mask.bool(), (self.num_img_tokens, 0), value=True)
        return self.connector(features), mask

    def forward(self, images, texts=None, gate_factor=1.0,
                return_segmentation_logits=False, return_features=False):
        """Return dense features, logits, or (logits, features) when both flags are set."""
        if texts is not None and (isinstance(texts, str) or len(texts) != images.shape[0]):
            raise ValueError("Pass one prompt per image.")
        tower = self.vision_model.vision_model
        x = tower.embeddings(images.to(dtype=self.vision_model.dtype))
        if texts is None or gate_factor == 0.0:
            x = tower.encoder(inputs_embeds=x).last_hidden_state
        else:
            text_features, attention_mask = self._text_features(texts, x.device)
            for i, layer in enumerate(tower.encoder.layers):
                if i in self.steering_layers:
                    x = self.gated_cross_attn[str(i)](x, text_features, attention_mask, gate_factor)
                x = layer(x, attention_mask=None)
                # Older Transformers SigLIP blocks return a one-element tuple.
                if isinstance(x, tuple):
                    x = x[0]
        # Scale-RAE selects hidden_states[-1] before the affine post_layernorm.
        features = F.layer_norm(x.to(images.dtype), (self.feature_dim,), eps=1e-6)
        if return_segmentation_logits:
            logits = self.lin_seg_head(features).squeeze(-1)
            return (logits, features) if return_features else logits
        return features

    def get_dense_features(self, images, texts=None, gate_factor=1.0):
        return self(images, texts, gate_factor=gate_factor)

    def get_global_features(self, images, texts=None, gate_factor=1.0):
        return self.get_dense_features(images, texts, gate_factor).mean(dim=1)
