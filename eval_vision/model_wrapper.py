"""Frozen model inference with task-independent steering and calibration."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

MODES = ("unsteered", "steered", "gate_scaled", "cfg")


@dataclass
class Heatmaps:
    logits: torch.Tensor
    softmax: torch.Tensor
    sigmoid: torch.Tensor
    presence: torch.Tensor


class VisionModel:
    def __init__(self, model, device, mode="steered", gate_factor=0.6, cfg_alpha=0.3,
                 presence_fallback="max_logit"):
        self.model = model.eval()
        self.device = torch.device(device)
        self.mode = mode
        self.cfg_alpha = cfg_alpha
        self.presence_fallback = presence_fallback
        self.image_size = tuple(model.image_size)
        self.patch_size = model.patch_size
        self.transform = model.get_transforms()
        normalize = next(t for t in reversed(self.transform.transforms)
                         if isinstance(t, transforms.Normalize))
        self.spatial_transform = transforms.Compose([
            transforms.Resize(self.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(), normalize,
        ])
        if mode == "gate_scaled":
            model.set_gate_factor(gate_factor)
        trunk = getattr(getattr(model, "vision_model", None), "trunk", None)
        self.last_attention = None if trunk is None else trunk.blocks[-1].attn
        if self.last_attention is not None:
            self.last_attention.register_forward_hook(self._release_attention)

    @classmethod
    def load(cls, checkpoint, device, model_class=None, **kwargs):
        if model_class is None:
            from steervit import SteerViT
            model_class = SteerViT
        return cls(model_class.from_pretrained(str(checkpoint), device=device), device, **kwargs)

    @staticmethod
    def _release_attention(module, _inputs, _output):
        if hasattr(module, "attn_map"):
            module.attn_map = None

    def tensor(self, images, *, spatial=False):
        if isinstance(images, torch.Tensor):
            tensor = images if images.ndim == 4 else images.unsqueeze(0)
        else:
            if isinstance(images, Image.Image):
                images = [images]
            transform = self.spatial_transform if spatial else self.transform
            tensor = torch.stack([transform(image.convert("RGB")) for image in images])
        return tensor

    def grid(self, images=None):
        height, width = self.image_size if images is None else images.shape[-2:]
        return height // self.patch_size, width // self.patch_size

    def _inputs(self, images, texts):
        images = self.tensor(images).to(self.device, non_blocking=True)
        if self.mode == "unsteered":
            texts = None
        elif isinstance(texts, str):
            texts = [texts] * len(images)
        elif texts is not None:
            texts = list(texts)
            if len(texts) != len(images):
                raise ValueError("Supply one prompt per image")
        return images, texts

    def _differential(self, predict, images, texts):
        try:
            conditioned = predict(images, texts).float()
            if self.mode == "cfg" and texts is not None and self.cfg_alpha != 0:
                conditioned = conditioned - self.cfg_alpha * predict(images, None).float()
            return conditioned
        finally:
            # The upstream attention extractor installs persistent hooks when
            # first used by MOSAIC. Clear any output captured on later forwards.
            extractor = getattr(self.model, "attention_extractor", None)
            hooks = getattr(extractor, "hooks", None)
            if hooks is not None:
                hooks.get_output(device=images.device)

    @torch.inference_mode()
    def encode_global(self, images, texts=None, *, normalize=True):
        images, texts = self._inputs(images, texts)
        features = self._differential(self.model.get_global_features, images, texts)
        if not torch.isfinite(features).all():
            raise ValueError(f"Nonfinite global features for prompts {texts!r}")
        return F.normalize(features, dim=-1) if normalize or self.mode == "cfg" else features

    @torch.inference_mode()
    def encode_dense(self, images, texts=None):
        images, texts = self._inputs(images, texts)
        return self._differential(self.model.get_dense_features, images, texts)

    def _segmentation_logits(self, images, texts):
        logits = self.model(images, texts, return_segmentation_logits=True).flatten(1).float()
        patches = self.grid(images)[0] * self.grid(images)[1]
        if logits.shape[1] == patches + 1 and getattr(self.model, "null_logit", None) is not None:
            logits = logits[:, :-1]
        if logits.shape[1] != patches:
            raise ValueError(f"Expected {patches} segmentation logits, got {logits.shape[1]}")
        return logits

    @torch.inference_mode()
    def predict_heatmaps(self, images, texts=None):
        images, texts = self._inputs(images, texts)
        logits = self._differential(self._segmentation_logits, images, texts)
        softmax = logits.softmax(dim=-1)
        sigmoid = logits.sigmoid()
        use_native = self.mode != "cfg" or texts is None or self.cfg_alpha == 0
        null_logit = getattr(self.model, "null_logit", None)
        from_logits = getattr(self.model, "presence_from_logits", None)
        native_presence = getattr(self.model, "get_presence_score", None)
        native_maps = getattr(self.model, "get_calibrated_heatmaps", None)
        if null_logit is not None and callable(from_logits):
            presence = from_logits(logits)
        elif use_native and callable(native_presence) and not callable(from_logits):
            presence = self._differential(native_presence, images, texts)
        elif null_logit is not None:
            presence = (logits.logsumexp(dim=-1) - torch.as_tensor(null_logit, device=logits.device)).sigmoid()
        elif self.presence_fallback == "neg_entropy":
            presence = (softmax * logits.log_softmax(dim=-1)).sum(dim=-1)
        else:
            presence = logits.amax(dim=-1)

        # Downsample calibrated pixel maps when the model exposes that API.
        # The legacy in-tree sigmoid method is already represented above.
        if use_native and callable(native_maps) and (null_logit is not None or not callable(from_logits)):
            maps = self._differential(native_maps, images, texts)
            if maps.ndim == 2:
                maps = maps.reshape(len(images), 1, *self.grid(images))
            elif maps.ndim == 3:
                maps = maps.unsqueeze(1)
            sigmoid = F.interpolate(maps.float(), size=self.grid(images), mode="bilinear",
                                    align_corners=False).flatten(1)
        return Heatmaps(logits, softmax, sigmoid, presence.reshape(-1).float())

    def is_present(self, score):
        if getattr(self.model, "null_logit", None) is not None or (
            callable(getattr(self.model, "get_presence_score", None))
            and not callable(getattr(self.model, "presence_from_logits", None))
            and self.mode != "cfg"
        ):
            threshold = 0.5
        elif self.presence_fallback == "neg_entropy":
            from math import log

            height, width = self.grid()
            threshold = -0.5 * log(height * width)
        else:
            threshold = 0.0
        return score >= threshold

    def predict_cls_attention(self, images, texts=None, **kwargs):
        with torch.inference_mode():
            images, texts = self._inputs(images, texts)
            try:
                return self._differential(
                    lambda batch, prompts: self.model.get_attention_heatmaps(batch, prompts, **kwargs),
                    images, texts,
                )
            finally:
                if self.last_attention is not None:
                    self._release_attention(self.last_attention, None, None)
