from __future__ import annotations

import math
import torch
from torch import nn


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4 for 2D sin-cos position embedding.")
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.meshgrid(grid_w, grid_h, indexing="xy")
    grid = torch.stack(grid, dim=0)
    grid = grid.reshape(2, 1, grid_size, grid_size)
    pos_embed = _get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    return pos_embed


def _get_2d_sincos_pos_embed_from_grid(embed_dim: int, grid: torch.Tensor) -> torch.Tensor:
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return torch.cat([emb_h, emb_w], dim=1)


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    pos = pos.reshape(-1)
    out = torch.einsum("m,d->md", pos, omega)
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)
    return torch.cat([emb_sin, emb_cos], dim=1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(timestep_embedding(t, self.hidden_dim))


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes: int, hidden_dim: int, dropout_prob: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        self.embedding = nn.Embedding(num_classes + 1, hidden_dim)
        self.null_label = num_classes

    def token_drop(self, labels: torch.Tensor) -> torch.Tensor:
        if self.dropout_prob <= 0:
            return labels
        drop_ids = torch.rand(labels.shape, device=labels.device) < self.dropout_prob
        labels = torch.where(drop_ids, torch.full_like(labels, self.null_label), labels)
        return labels

    def forward(
        self,
        labels: torch.Tensor | None,
        train: bool = True,
        force_drop: bool | torch.Tensor = False,
    ) -> torch.Tensor:
        if labels is None:
            # This path is only used when batch size can be inferred externally by caller through zeros_like.
            raise ValueError("labels cannot be None inside LabelEmbedder.forward; pass explicit null labels.")
        if isinstance(force_drop, torch.Tensor):
            mask = force_drop.to(device=labels.device, dtype=torch.bool)
            if mask.shape != labels.shape:
                raise ValueError("Tensor force_drop mask must have the same shape as labels.")
            labels = torch.where(mask, torch.full_like(labels, self.null_label), labels)
        elif force_drop:
            labels = torch.full_like(labels, self.null_label)
        elif train:
            labels = self.token_drop(labels)
        return self.embedding(labels)
