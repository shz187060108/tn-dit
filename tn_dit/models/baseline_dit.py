from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import torch
from torch import nn

from .embeddings import TimestepEmbedder, LabelEmbedder, get_2d_sincos_pos_embed
from .dit_blocks import DiTBlock
from .tn_dit import PatchEmbed, TNDiTOutput


class BaselineDiT(nn.Module):
    """Plain DiT baseline with the same diffusion interface as TN-DiT.

    This is included so experiments can use parameter/depth-matched baselines
    instead of comparing TN-DiT only against a vague external model.
    """

    def __init__(
        self,
        image_size: int = 32,
        in_channels: int = 3,
        patch_size: int = 4,
        hidden_dim: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, hidden_dim)
        pos = get_2d_sincos_pos_embed(hidden_dim, self.patch_embed.grid_size)
        self.register_buffer("pos_embed", pos.unsqueeze(0), persistent=False)
        self.time_embed = TimestepEmbedder(hidden_dim)
        self.label_embed = LabelEmbedder(num_classes, hidden_dim, class_dropout_prob)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, patch_size * patch_size * in_channels)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        p = self.patch_size
        g = self.patch_embed.grid_size
        c = self.in_channels
        x = self.head(tokens).reshape(b, g, g, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(b, c, g * p, g * p)
        return x

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        force_drop_labels: bool | torch.Tensor = False,
        branch_mode: str = "full",
    ) -> TNDiTOutput:
        cond = self.time_embed(t) + self.label_embed(y, train=self.training, force_drop=force_drop_labels)
        tokens = self.patch_embed(x) + self.pos_embed.to(x.device)
        for block in self.blocks:
            tokens = block(tokens, cond)
        tokens = self.norm(tokens)
        pred = self._unpatchify(tokens)
        empty_basis = x.new_zeros((x.shape[0], 0, x.shape[1], x.shape[2], x.shape[3]))
        empty_coeff = x.new_zeros((x.shape[0], 0))
        zero = torch.zeros_like(pred)
        return TNDiTOutput(pred=pred, normal=zero, tangent=pred, basis=empty_basis, coeff=empty_coeff, raw_normal=zero, mode="baseline")

    @torch.no_grad()
    def forward_with_cfg(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, guidance_scale: float = 1.0, branch_mode: str = "full") -> torch.Tensor:
        if guidance_scale == 1.0:
            return self.forward(x, t, y, branch_mode=branch_mode).pred
        batch = x.shape[0]
        drop_mask = torch.cat(
            [
                torch.zeros(batch, device=x.device, dtype=torch.bool),
                torch.ones(batch, device=x.device, dtype=torch.bool),
            ]
        )
        both = self.forward(
            torch.cat([x, x], dim=0),
            torch.cat([t, t], dim=0),
            torch.cat([y, y], dim=0),
            force_drop_labels=drop_mask,
            branch_mode=branch_mode,
        ).pred
        cond, uncond = both.chunk(2, dim=0)
        return uncond + guidance_scale * (cond - uncond)


def build_baseline_dit(cfg: Dict) -> BaselineDiT:
    m = cfg["model"]
    return BaselineDiT(
        image_size=int(m.get("image_size", 32)),
        in_channels=int(m.get("in_channels", 3)),
        patch_size=int(m.get("patch_size", 4)),
        hidden_dim=int(m.get("hidden_dim", 256)),
        depth=int(m.get("depth", 8)),
        num_heads=int(m.get("num_heads", 8)),
        mlp_ratio=float(m.get("mlp_ratio", 4.0)),
        dropout=float(m.get("dropout", 0.0)),
        num_classes=int(m.get("num_classes", 10)),
        class_dropout_prob=float(m.get("class_dropout_prob", 0.1)),
    )
