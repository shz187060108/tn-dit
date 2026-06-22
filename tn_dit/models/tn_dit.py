from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import torch
from torch import nn
import torch.nn.functional as F

from .embeddings import TimestepEmbedder, LabelEmbedder, get_2d_sincos_pos_embed
from .dit_blocks import DiTBlock


@dataclass
class TNDiTOutput:
    pred: torch.Tensor
    normal: torch.Tensor
    tangent: torch.Tensor
    basis: torch.Tensor
    coeff: torch.Tensor
    raw_normal: torch.Tensor
    mode: str = "full"


class PatchEmbed(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, hidden_dim: int):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size.")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)

    def forward_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_map(x).flatten(2).transpose(1, 2)


class PatchFiLMBlock(nn.Module):
    """Depthwise-separable FiLM block operating on the patch grid."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        groups = min(32, channels)
        while channels % groups != 0:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)
        self.cond = nn.Linear(cond_dim, 2 * channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.pointwise(self.depthwise(x)))
        scale, shift = self.cond(cond).chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return F.silu(h)


class NormalContractionBranch(nn.Module):
    """Cheap local return field sharing the model's patch stem.

    The time-conditioned linear skip captures the Gaussian radial term, while the
    depthwise patch-grid network only has to learn local deviations from it.
    """

    def __init__(
        self,
        stem_channels: int,
        hidden_channels: int,
        cond_dim: int,
        out_channels: int,
        patch_size: int,
        image_size: int,
        class_rank: int = 4,
        depth: int = 2,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.in_proj = nn.Conv2d(stem_channels, hidden_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [PatchFiLMBlock(hidden_channels, cond_dim) for _ in range(max(1, depth))]
        )
        self.out = nn.Conv2d(hidden_channels, out_channels * self.patch_size ** 2, kernel_size=1)
        self.skip = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, out_channels))
        self.class_coeff = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, class_rank))
        self.class_atoms = nn.Parameter(
            torch.zeros(class_rank, out_channels, image_size, image_size)
        )
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.skip[-1].weight)
        nn.init.zeros_(self.skip[-1].bias)

    def forward(
        self,
        stem: torch.Tensor,
        x: torch.Tensor,
        cond: torch.Tensor,
        label: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(stem)
        for block in self.blocks:
            h = h + block(h, cond)
        local = F.pixel_shuffle(self.out(h), self.patch_size)
        radial = self.skip(cond)[:, :, None, None] * x
        prototype = self.class_coeff(label) @ self.class_atoms.flatten(1)
        prototype = prototype.reshape(x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        return local + radial + tau.square()[:, None, None, None] * prototype


class TangentBasisEstimator(nn.Module):
    """Separable rank-K tangent chart: spatial coordinates times patch atoms."""

    def __init__(
        self,
        hidden_dim: int,
        out_channels: int,
        image_size: int,
        patch_grid: int,
        patch_size: int,
        rank: int,
        orthonormalize_mode: str = "none",
    ):
        super().__init__()
        if orthonormalize_mode not in {"none", "qr"}:
            raise ValueError("orthonormalize_mode must be 'none' or 'qr'.")
        self.out_channels = out_channels
        self.image_size = image_size
        self.patch_grid = patch_grid
        self.patch_size = patch_size
        self.rank = rank
        self.orthonormalize_mode = orthonormalize_mode

        self.coord_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, rank),
        )
        self.patch_atoms = nn.Parameter(
            torch.randn(rank, out_channels, patch_size, patch_size) * 0.02
        )
        self.coeff_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, rank),
        )
        nn.init.zeros_(self.coeff_head[-1].weight)
        nn.init.zeros_(self.coeff_head[-1].bias)

    def _normalize(self, basis: torch.Tensor) -> torch.Tensor:
        b, k, c, h, w = basis.shape
        flat = basis.flatten(2)
        flat = flat / (flat.norm(dim=-1, keepdim=True) + 1e-6)
        if self.orthonormalize_mode == "qr" and k > 0:
            q, _ = torch.linalg.qr(flat.transpose(1, 2).float(), mode="reduced")
            flat = q.transpose(1, 2).to(basis.dtype)
        return flat.reshape(b, k, c, h, w)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, _ = tokens.shape
        pooled = tokens.mean(dim=1)
        coords = self.coord_head(tokens).transpose(1, 2)
        coords = coords.reshape(b, self.rank, self.patch_grid, self.patch_grid)
        patches = torch.einsum("bkij,kcpq->bkcijpq", coords, self.patch_atoms)
        basis = patches.permute(0, 1, 2, 3, 5, 4, 6).reshape(
            b, self.rank, self.out_channels, self.image_size, self.image_size
        )
        basis = self._normalize(basis)
        coeff = self.coeff_head(pooled)
        return basis, coeff


class TangentNormalDiT(nn.Module):
    def __init__(
        self,
        image_size: int = 32,
        in_channels: int = 3,
        patch_size: int = 4,
        hidden_dim: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        tangent_rank: int = 16,
        normal_channels: int = 128,
        normal_depth: int = 2,
        dropout: float = 0.0,
        num_classes: int = 10,
        class_dropout_prob: float = 0.1,
        orthonormalize_mode: str = "none",
        qr_orthonormalize: bool | None = None,
        normal_project: bool = True,
        normal_condition: str = "time_only",
        normal_label_scale: float = 0.0,
        detach_normal_projection: bool = True,
        diffusion_timesteps: int = 1000,
        normal_class_rank: int = 4,
        tangent_residual: bool = True,
    ):
        super().__init__()
        if qr_orthonormalize is not None:
            orthonormalize_mode = "qr" if bool(qr_orthonormalize) else orthonormalize_mode
        if normal_condition not in {"time_only", "weak_label", "noise_gated_label", "full"}:
            raise ValueError("normal_condition must be time_only, weak_label, noise_gated_label, or full.")
        self.image_size = image_size
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.tangent_rank = tangent_rank
        self.normal_project = normal_project
        self.normal_condition = normal_condition
        self.normal_label_scale = float(normal_label_scale)
        self.detach_normal_projection = bool(detach_normal_projection)
        self.diffusion_timesteps = int(diffusion_timesteps)

        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, hidden_dim)
        pos = get_2d_sincos_pos_embed(hidden_dim, self.patch_embed.grid_size)
        self.register_buffer("pos_embed", pos.unsqueeze(0), persistent=False)

        self.time_embed = TimestepEmbedder(hidden_dim)
        self.label_embed = LabelEmbedder(num_classes, hidden_dim, class_dropout_prob)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)

        self.tangent = TangentBasisEstimator(
            hidden_dim=hidden_dim,
            out_channels=in_channels,
            image_size=image_size,
            patch_grid=self.patch_embed.grid_size,
            patch_size=patch_size,
            rank=tangent_rank,
            orthonormalize_mode=orthonormalize_mode,
        )
        self.tangent_residual = bool(tangent_residual)
        self.tangent_residual_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, patch_size * patch_size * in_channels),
        )
        nn.init.zeros_(self.tangent_residual_head[-1].weight)
        nn.init.zeros_(self.tangent_residual_head[-1].bias)
        self.normal = NormalContractionBranch(
            stem_channels=hidden_dim,
            hidden_channels=normal_channels,
            cond_dim=hidden_dim,
            out_channels=in_channels,
            patch_size=patch_size,
            image_size=image_size,
            class_rank=normal_class_rank,
            depth=normal_depth,
        )

    def encode_condition_parts(
        self,
        t: torch.Tensor,
        y: torch.Tensor,
        force_drop_labels: bool | torch.Tensor = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        time = self.time_embed(t)
        label = self.label_embed(y, train=self.training, force_drop=force_drop_labels)
        tangent_cond = time + label
        if self.normal_condition == "time_only":
            normal_cond = time
        elif self.normal_condition == "weak_label":
            normal_cond = time + self.normal_label_scale * label
        elif self.normal_condition == "noise_gated_label":
            tau = (t.float() / max(float(self.diffusion_timesteps - 1), 1.0)).clamp(0, 1)
            label_gate = tau.square().unsqueeze(-1)
            normal_cond = time + self.normal_label_scale * label_gate * label
        else:
            normal_cond = time + label
        return time, label, tangent_cond, normal_cond

    def encode_condition(
        self,
        t: torch.Tensor,
        y: torch.Tensor,
        force_drop_labels: bool | torch.Tensor = False,
    ) -> torch.Tensor:
        return self.encode_condition_parts(t, y, force_drop_labels)[2]

    def encode_tokens(self, stem: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        tokens = stem.flatten(2).transpose(1, 2) + self.pos_embed.to(stem.device)
        for block in self.blocks:
            tokens = block(tokens, cond)
        return self.final_norm(tokens)

    def unpatchify_tangent_residual(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        p = self.patch_embed.patch_size
        g = self.patch_embed.grid_size
        residual = self.tangent_residual_head(tokens).reshape(
            b, g, g, p, p, self.in_channels
        )
        return residual.permute(0, 5, 1, 3, 2, 4).reshape(
            b, self.in_channels, g * p, g * p
        )

    @staticmethod
    def project_onto(raw: torch.Tensor, basis: torch.Tensor, eps: float = 1e-4, detach_basis: bool = False) -> torch.Tensor:
        if basis.numel() == 0 or basis.shape[1] == 0:
            return torch.zeros_like(raw)
        u = basis.detach() if detach_basis else basis
        with torch.autocast(device_type=raw.device.type, enabled=False):
            raw_flat = raw.float().flatten(1)
            u_flat = u.float().flatten(2)
            gram = torch.einsum("bkl,bml->bkm", u_flat, u_flat)
            eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype).unsqueeze(0)
            rhs = torch.einsum("bkl,bl->bk", u_flat, raw_flat).unsqueeze(-1)
            coeff = torch.linalg.solve(gram + eps * eye, rhs).squeeze(-1)
            proj = torch.einsum("bk,bkl->bl", coeff, u_flat)
        return proj.reshape_as(raw).to(raw.dtype)

    @classmethod
    def project_out(cls, raw: torch.Tensor, basis: torch.Tensor, eps: float = 1e-4, detach_basis: bool = False) -> torch.Tensor:
        return raw - cls.project_onto(raw, basis, eps=eps, detach_basis=detach_basis)

    @staticmethod
    def project_out_vector(raw: torch.Tensor, tangent: torch.Tensor, detach_tangent: bool = True) -> torch.Tensor:
        direction = tangent.detach() if detach_tangent else tangent
        raw_flat = raw.flatten(1)
        direction_flat = direction.flatten(1)
        scale = (raw_flat * direction_flat).sum(dim=1, keepdim=True)
        scale = scale / direction_flat.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-6)
        return raw - (scale * direction_flat).reshape_as(raw)

    @staticmethod
    def compose_tangent(basis: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
        if basis.numel() == 0 or basis.shape[1] == 0:
            raise ValueError("Cannot compose tangent with empty basis.")
        return torch.einsum("bk,bkchw->bchw", coeff, basis)

    def _empty_basis_output(self, x: torch.Tensor, mode: str, pred: torch.Tensor, normal: torch.Tensor, tangent: torch.Tensor, raw_normal: torch.Tensor) -> TNDiTOutput:
        basis = x.new_zeros((x.shape[0], 0, x.shape[1], x.shape[2], x.shape[3]))
        coeff = x.new_zeros((x.shape[0], 0))
        return TNDiTOutput(pred=pred, normal=normal, tangent=tangent, basis=basis, coeff=coeff, raw_normal=raw_normal, mode=mode)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        force_drop_labels: bool | torch.Tensor = False,
        branch_mode: str = "full",
    ) -> TNDiTOutput:
        _, label_cond, tangent_cond, normal_cond = self.encode_condition_parts(t, y, force_drop_labels=force_drop_labels)
        tau = (t.float() / max(float(self.diffusion_timesteps - 1), 1.0)).clamp(0, 1)
        stem = self.patch_embed.forward_map(x)

        if branch_mode == "normal_only":
            raw_normal = self.normal(stem, x, normal_cond, label_cond, tau)
            zero = torch.zeros_like(raw_normal)
            return self._empty_basis_output(x, "normal_only", raw_normal, raw_normal, zero, raw_normal)

        tokens = self.encode_tokens(stem, tangent_cond)
        basis, coeff = self.tangent(tokens)
        tangent = self.compose_tangent(basis, coeff)
        if self.tangent_residual:
            tangent = tangent + self.unpatchify_tangent_residual(tokens)

        if branch_mode == "tangent_only":
            zero = torch.zeros_like(tangent)
            return TNDiTOutput(pred=tangent, normal=zero, tangent=tangent, basis=basis, coeff=coeff, raw_normal=zero, mode="tangent_only")

        raw_normal = self.normal(stem, x, normal_cond, label_cond, tau)
        if self.normal_project:
            normal = self.project_out_vector(
                raw_normal,
                tangent,
                detach_tangent=self.detach_normal_projection,
            )
        else:
            normal = raw_normal
        pred = tangent + normal
        return TNDiTOutput(pred=pred, normal=normal, tangent=tangent, basis=basis, coeff=coeff, raw_normal=raw_normal, mode="full")

    @torch.no_grad()
    def forward_with_cfg(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, guidance_scale: float = 1.0, branch_mode: str = "full") -> torch.Tensor:
        if guidance_scale == 1.0 or branch_mode == "normal_only":
            # The cheap route uses one conditional pass. At low noise its label gate
            # vanishes; at high noise the conditional FiLM already carries semantics.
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


def build_tn_dit(cfg: Dict) -> TangentNormalDiT:
    m = cfg["model"]
    return TangentNormalDiT(
        image_size=int(m.get("image_size", 32)),
        in_channels=int(m.get("in_channels", 3)),
        patch_size=int(m.get("patch_size", 4)),
        hidden_dim=int(m.get("hidden_dim", 256)),
        depth=int(m.get("depth", 8)),
        num_heads=int(m.get("num_heads", 8)),
        mlp_ratio=float(m.get("mlp_ratio", 4.0)),
        tangent_rank=int(m.get("tangent_rank", 16)),
        normal_channels=int(m.get("normal_channels", 128)),
        normal_depth=int(m.get("normal_depth", 2)),
        dropout=float(m.get("dropout", 0.0)),
        num_classes=int(m.get("num_classes", 10)),
        class_dropout_prob=float(m.get("class_dropout_prob", 0.1)),
        orthonormalize_mode=str(m.get("orthonormalize_mode", "none")),
        qr_orthonormalize=m.get("qr_orthonormalize", None),
        normal_project=bool(m.get("normal_project", True)),
        normal_condition=str(m.get("normal_condition", "time_only")),
        normal_label_scale=float(m.get("normal_label_scale", 0.0)),
        detach_normal_projection=bool(m.get("detach_normal_projection", True)),
        diffusion_timesteps=int(cfg.get("diffusion", {}).get("timesteps", 1000)),
        normal_class_rank=int(m.get("normal_class_rank", 4)),
        tangent_residual=bool(m.get("tangent_residual", True)),
    )


def build_model(cfg: Dict) -> TangentNormalDiT:
    return build_tn_dit(cfg)
