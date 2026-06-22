from __future__ import annotations

from pathlib import Path
import torch
from torchvision.utils import save_image, make_grid


def denormalize(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1.0) * 0.5


def save_image_grid(x: torch.Tensor, path: str | Path, nrow: int = 8) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = make_grid(denormalize(x.detach().cpu()), nrow=nrow)
    save_image(grid, path)
