"""Native linear adapters and strict trainable-only checkpoint I/O."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_linear, r, alpha, dropout=0.0):
        super().__init__()
        if not isinstance(base_linear, nn.Linear) or r < 1:
            raise ValueError("LoRA requires a linear layer and a positive rank")
        self.base = base_linear.requires_grad_(False)
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(self.base.weight.new_empty(r, self.base.in_features))
        self.lora_B = nn.Parameter(self.base.weight.new_zeros(self.base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        hidden = F.linear(self.dropout(inputs).to(self.lora_A.dtype), self.lora_A)
        base = self.base(inputs)
        return base + (F.linear(hidden, self.lora_B) * self.scale).to(base.dtype)


def inject_lora(module, target_suffixes, r, alpha, dropout=0.0):
    suffixes = tuple(target_suffixes)
    paths = [name for name, layer in module.named_modules() if isinstance(layer, nn.Linear)
             and any(name == suffix or name.endswith("." + suffix) for suffix in suffixes)]
    if not paths:
        raise ValueError(f"No linear layers matched {suffixes}")
    for path in paths:
        prefix, _, name = path.rpartition(".")
        parent = module.get_submodule(prefix)
        setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))
    return paths


def extract_trainable_state_dict(model):
    return {name: param.detach().to(device="cpu", copy=True)
            for name, param in model.named_parameters() if param.requires_grad}


@torch.no_grad()
def load_trainable_state_dict(model, state_dict):
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if params.keys() != state_dict.keys():
        raise ValueError(f"Trainable keys differ: missing {params.keys() - state_dict.keys()}, "
                         f"unexpected {state_dict.keys() - params.keys()}")
    for name, param in params.items():
        if param.shape != state_dict[name].shape:
            raise ValueError(f"Checkpoint shape mismatch for {name}")
    for name, param in params.items():
        param.copy_(state_dict[name])
