from __future__ import annotations

from copy import deepcopy
import torch
from torch import nn


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.ema_model = deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_params = dict(self.ema_model.named_parameters())
        model_params = dict(model.named_parameters())
        for name, p in model_params.items():
            if name in ema_params:
                ema_params[name].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        ema_buffers = dict(self.ema_model.named_buffers())
        model_buffers = dict(model.named_buffers())
        for name, b in model_buffers.items():
            if name in ema_buffers:
                ema_buffers[name].copy_(b.detach())

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, state):
        self.ema_model.load_state_dict(state)
