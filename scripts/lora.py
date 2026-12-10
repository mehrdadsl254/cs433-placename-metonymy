"""LoRA: small trainable low-rank updates on frozen linear layers (Hu et al. 2022).

Written here in a few lines instead of using the peft package, so that the
code has no extra dependency and its behaviour is easy to check in tests.

For a frozen layer y = W x, LoRA adds (alpha / rank) * B A x, where A is
rank x in and B is out x rank. B starts at zero, so the model is unchanged
before training. A and B stay in float32 even when the base model is fp16.
"""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        result = self.base(x)
        update = (self.dropout(x).to(self.lora_a.dtype) @ self.lora_a.t()) @ self.lora_b.t()
        return result + (update * self.scale).to(result.dtype)


def add_lora(model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=16, alpha=32, dropout=0.05):
    """Freeze the model and wrap every linear layer whose name is in targets.

    Returns the number of wrapped layers.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    wrapped = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank, alpha, dropout))
                wrapped += 1
    if wrapped == 0:
        raise ValueError(f"no linear layer named {targets} in this model")
    return wrapped


def lora_parameters(model):
    return [parameter for name, parameter in model.named_parameters() if "lora_" in name]


def lora_state_dict(model):
    """Only the adapter weights (a few MB to a few hundred MB), on the CPU."""
    return {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items() if "lora_" in name}


def load_lora_state_dict(model, state):
    missing = set(state) - set(model.state_dict())
    if missing:
        raise KeyError(f"adapter weights not found in the model: {sorted(missing)[:3]}")
    model.load_state_dict(state, strict=False)
