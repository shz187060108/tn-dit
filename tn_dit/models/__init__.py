from __future__ import annotations

from .tn_dit import TangentNormalDiT, TNDiTOutput, build_tn_dit
from .baseline_dit import BaselineDiT, build_baseline_dit


def build_model(cfg: dict):
    arch = str(cfg.get("model", {}).get("architecture", "tn_dit")).lower()
    if arch in {"tn_dit", "tangent_normal", "tangent_normal_dit"}:
        return build_tn_dit(cfg)
    if arch in {"baseline_dit", "dit", "plain_dit"}:
        return build_baseline_dit(cfg)
    raise ValueError(f"Unknown model architecture: {arch}")
