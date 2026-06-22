from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import torch
import torch.nn.functional as F
from torch import nn

from .schedules import make_beta_schedule


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    b = t.shape[0]
    out = a.gather(-1, t.long()).float()
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


@dataclass
class DiffusionLossOutput:
    loss: torch.Tensor
    metrics: Dict[str, torch.Tensor]


def _project_onto(x: torch.Tensor, basis: torch.Tensor, eps: float = 1e-4, detach_basis: bool = False) -> torch.Tensor:
    if basis.numel() == 0 or basis.shape[1] == 0:
        return torch.zeros_like(x)
    u = basis.detach() if detach_basis else basis
    with torch.autocast(device_type=x.device.type, enabled=False):
        flat = x.float().flatten(1)
        u_flat = u.float().flatten(2)
        gram = torch.einsum("bkl,bml->bkm", u_flat, u_flat)
        eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype).unsqueeze(0)
        rhs = torch.einsum("bkl,bl->bk", u_flat, flat).unsqueeze(-1)
        coeff = torch.linalg.solve(gram + eps * eye, rhs).squeeze(-1)
        proj = torch.einsum("bk,bkl->bl", coeff, u_flat)
    return proj.reshape_as(x).to(x.dtype)


def _basis_orth_loss(basis: torch.Tensor) -> torch.Tensor:
    if basis.numel() == 0 or basis.shape[1] == 0:
        return basis.new_zeros(())
    flat = basis.flatten(2)
    gram = torch.einsum("bkl,bml->bkm", flat, flat)
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype).unsqueeze(0)
    return F.mse_loss(gram, eye.expand_as(gram))


def _responsibility_weights(t: torch.Tensor, timesteps: int, sigma: float = 0.23) -> tuple[torch.Tensor, torch.Tensor]:
    tau = t.float() / max(float(timesteps - 1), 1.0)
    tangent = torch.exp(-((tau - 0.5) ** 2) / (2.0 * sigma ** 2)).clamp(0.05, 1.0)
    normal = (1.0 - tangent + 0.05).clamp(0.05, 1.0)
    return tangent.reshape(-1, 1, 1, 1), normal.reshape(-1, 1, 1, 1)


def _label_preserving_delta(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    shift_y = torch.randint(-1, 2, (b,), device=x.device)
    shift_x = torch.randint(-1, 2, (b,), device=x.device)
    rolled = torch.stack([torch.roll(x[i], shifts=(int(shift_y[i]), int(shift_x[i])), dims=(-2, -1)) for i in range(b)], dim=0)
    color = 1.0 + 0.03 * torch.randn(b, c, 1, 1, device=x.device, dtype=x.dtype)
    bright = 0.02 * torch.randn(b, 1, 1, 1, device=x.device, dtype=x.dtype)
    aug = (rolled * color + bright).clamp(-1, 1)
    return aug - x


def _same_class_delta(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # External tangent proxy: same-label in-batch differences. Falls back to batch roll.
    b = x.shape[0]
    idx = torch.arange(b, device=x.device)
    partner = torch.roll(idx, shifts=1)
    for i in range(b):
        matches = idx[(y == y[i]) & (idx != i)]
        if matches.numel() > 0:
            partner[i] = matches[torch.randint(0, matches.numel(), (1,), device=x.device)]
    delta = (x[partner] - x).clamp(-2, 2)
    return delta


def _cosine_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    af = a.flatten(1)
    bf = b.flatten(1)
    return (af * bf).sum(dim=1).pow(2) / (af.pow(2).sum(dim=1).clamp_min(1e-6) * bf.pow(2).sum(dim=1).clamp_min(1e-6))


class GaussianDiffusion:
    def __init__(self, timesteps: int = 1000, beta_schedule: str = "cosine", prediction_type: str = "velocity"):
        if prediction_type not in {"epsilon", "velocity", "v"}:
            raise NotImplementedError("prediction_type must be 'epsilon' or 'velocity'.")
        if prediction_type == "v":
            prediction_type = "velocity"
        self.timesteps = int(timesteps)
        self.prediction_type = prediction_type
        betas = make_beta_schedule(beta_schedule, self.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    def to(self, device: torch.device | str) -> "GaussianDiffusion":
        for name, value in list(self.__dict__.items()):
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device))
        return self

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise

    def target(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        if self.prediction_type == "epsilon":
            return noise
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * noise - extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * x_start

    def pred_to_eps(self, pred: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.prediction_type == "epsilon":
            return pred
        return extract(self.sqrt_alphas_cumprod, t, x_t.shape) * pred + extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * x_t

    def pred_to_x0(self, pred: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if self.prediction_type == "epsilon":
            return (x_t - extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * pred) / extract(self.sqrt_alphas_cumprod, t, x_t.shape).clamp_min(1e-6)
        return extract(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t - extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * pred

    def _prediction_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        t: torch.Tensor,
        loss_cfg: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        per_image = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)
        gamma = float(loss_cfg.get("min_snr_gamma", 0.0))
        if gamma <= 0:
            unit_weight = torch.ones_like(per_image)
            return per_image.mean(), per_image.mean(), unit_weight.mean()

        alpha_bar = self.alphas_cumprod.gather(0, t.long()).float()
        snr = alpha_bar / (1.0 - alpha_bar).clamp_min(1e-8)
        clipped_snr = snr.clamp(max=gamma)
        if self.prediction_type == "velocity":
            weight = clipped_snr / (snr + 1.0)
        else:
            weight = clipped_snr / snr.clamp_min(1e-8)
        pred_loss = (per_image * weight.to(per_image.dtype)).mean()
        return pred_loss, per_image.mean(), weight.mean()

    def _branch_losses(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor, target: torch.Tensor, x_start: torch.Tensor, out, loss_cfg: dict):
        device = x_t.device
        zero = torch.zeros((), device=device, dtype=x_t.dtype)
        losses = {k: zero for k in [
            "orth_loss", "branch_loss", "normal_contraction", "x0_contraction_loss", "tangent_proxy_loss",
            "same_class_proxy_loss", "normal_proxy_suppression", "decorrelation", "normal_only_loss",
            "tangent_only_loss", "normal_class_sensitivity", "tangent_l2", "normal_l2", "capture_ratio",
        ]}
        if float(loss_cfg.get("tangent_l2_weight", 0.0)) > 0:
            losses["tangent_l2"] = out.tangent.flatten(1).pow(2).mean() if out.tangent.numel() else zero
        if float(loss_cfg.get("normal_l2_weight", 0.0)) > 0:
            losses["normal_l2"] = out.normal.flatten(1).pow(2).mean() if out.normal.numel() else zero
        if not (out.basis.numel() > 0 and out.basis.shape[1] > 0):
            return losses

        detach_branch_basis = bool(loss_cfg.get("detach_branch_basis", True))
        proj_eps = float(loss_cfg.get("projection_eps", 1e-4))
        tan_w, norm_w = _responsibility_weights(t, self.timesteps, sigma=float(loss_cfg.get("responsibility_sigma", 0.23)))
        if float(loss_cfg.get("orth_weight", 0.0)) > 0:
            losses["orth_loss"] = _basis_orth_loss(out.basis)

        needs_target_projection = any(
            float(loss_cfg.get(name, 0.0)) > 0
            for name in ("branch_weight", "normal_contraction_weight", "x0_contraction_weight")
        )
        tangent_target = normal_target = None
        if needs_target_projection:
            basis_target = out.basis.detach() if detach_branch_basis else out.basis
            tangent_target = _project_onto(target, basis_target, eps=proj_eps)
            normal_target = target - tangent_target
        if float(loss_cfg.get("branch_weight", 0.0)) > 0:
            losses["branch_loss"] = (tan_w * (out.tangent - tangent_target.detach()).pow(2)).mean() + (norm_w * (out.normal - normal_target.detach()).pow(2)).mean()
        if float(loss_cfg.get("normal_contraction_weight", 0.0)) > 0:
            step = float(loss_cfg.get("normal_contraction_step", 0.05))
            losses["normal_contraction"] = F.mse_loss(x_t - step * out.normal, x_t - step * normal_target.detach())
        if float(loss_cfg.get("x0_contraction_weight", 0.0)) > 0:
            x0_with_normal = self.pred_to_x0(tangent_target.detach() + out.normal, x_t, t)
            x0_without_normal = self.pred_to_x0(tangent_target.detach(), x_t, t)
            with_loss = (x0_with_normal - x_start).pow(2).mean(dim=(1, 2, 3))
            without_loss = (x0_without_normal - x_start).pow(2).mean(dim=(1, 2, 3))
            margin = float(loss_cfg.get("x0_contraction_margin", 0.0))
            losses["x0_contraction_loss"] = (norm_w.flatten() * with_loss).mean() + float(loss_cfg.get("x0_improvement_weight", 0.0)) * F.relu(with_loss - without_loss + margin).mean()

        proxy_weight = float(loss_cfg.get("tangent_proxy_weight", 0.0))
        same_weight = float(loss_cfg.get("same_class_proxy_weight", 0.0))
        if proxy_weight > 0 or same_weight > 0 or float(loss_cfg.get("normal_proxy_suppression_weight", 0.0)) > 0:
            delta = _label_preserving_delta(x_start)
            if self.prediction_type == "epsilon":
                delta_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape) * delta
            else:
                delta_t = -extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * delta
            proj_delta = _project_onto(delta_t, out.basis, eps=proj_eps)
            denom = delta_t.flatten(1).pow(2).mean(dim=1).clamp_min(1e-6)
            losses["tangent_proxy_loss"] = ((delta_t - proj_delta).flatten(1).pow(2).mean(dim=1) / denom).mean()
            losses["capture_ratio"] = (proj_delta.flatten(1).pow(2).mean(dim=1) / denom).mean().clamp(0, 10)
            losses["normal_proxy_suppression"] = _cosine_sq(out.normal, delta_t).mean()
        if same_weight > 0:
            delta2 = _same_class_delta(x_start, y)
            if self.prediction_type == "epsilon":
                delta2_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape) * delta2
            else:
                delta2_t = -extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * delta2
            proj2 = _project_onto(delta2_t, out.basis, eps=proj_eps)
            denom2 = delta2_t.flatten(1).pow(2).mean(dim=1).clamp_min(1e-6)
            losses["same_class_proxy_loss"] = ((delta2_t - proj2).flatten(1).pow(2).mean(dim=1) / denom2).mean()

        if float(loss_cfg.get("decorrelation_weight", 0.0)) > 0:
            losses["decorrelation"] = (out.normal.flatten(1) * out.tangent.flatten(1)).sum(dim=1).pow(2).mean() / (out.normal.flatten(1).shape[1] ** 2)

        if float(loss_cfg.get("normal_only_weight", 0.0)) > 0:
            # The full pass already computed the exact low-cost path output.
            losses["normal_only_loss"] = (norm_w * (out.raw_normal - target).pow(2)).mean()
        if float(loss_cfg.get("tangent_only_weight", 0.0)) > 0:
            losses["tangent_only_loss"] = (tan_w * (out.tangent - target).pow(2)).mean()
        if float(loss_cfg.get("normal_class_sensitivity_weight", 0.0)) > 0 and getattr(model, "num_classes", 0) > 1:
            if getattr(model, "normal_condition", None) != "time_only":
                y_alt = (y + torch.randint(1, int(model.num_classes), y.shape, device=y.device)) % int(model.num_classes)
                normal_b = model(x_t, t, y_alt, branch_mode="normal_only").pred
                losses["normal_class_sensitivity"] = (out.raw_normal - normal_b).flatten(1).pow(2).mean()
        return losses

    def training_losses(self, model: nn.Module, x_start: torch.Tensor, y: torch.Tensor, loss_cfg: dict) -> DiffusionLossOutput:
        b = x_start.shape[0]
        device = x_start.device
        t = torch.randint(0, self.timesteps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        target = self.target(x_start, t, noise)
        out = model(x_t, t, y)
        pred_loss, pred_raw_loss, min_snr_weight = self._prediction_loss(out.pred, target, t, loss_cfg)
        losses = self._branch_losses(model, x_t, t, y, target, x_start, out, loss_cfg)
        total = float(loss_cfg.get("pred_weight", 1.0)) * pred_loss
        weights = {
            "orth_loss": "orth_weight", "branch_loss": "branch_weight", "normal_contraction": "normal_contraction_weight",
            "x0_contraction_loss": "x0_contraction_weight", "decorrelation": "decorrelation_weight",
            "tangent_proxy_loss": "tangent_proxy_weight", "same_class_proxy_loss": "same_class_proxy_weight",
            "normal_proxy_suppression": "normal_proxy_suppression_weight", "normal_only_loss": "normal_only_weight",
            "tangent_only_loss": "tangent_only_weight", "normal_class_sensitivity": "normal_class_sensitivity_weight",
            "tangent_l2": "tangent_l2_weight", "normal_l2": "normal_l2_weight",
        }
        for name, wname in weights.items():
            total = total + float(loss_cfg.get(wname, 0.0)) * losses[name]
        metrics = {
            "loss": total.detach(),
            "pred_loss": pred_loss.detach(),
            "pred_raw_loss": pred_raw_loss.detach(),
            "min_snr_weight": min_snr_weight.detach(),
        }
        for k, v in losses.items():
            metrics[k] = v.detach()
        metrics["tangent_norm"] = out.tangent.flatten(1).norm(dim=1).mean().detach() if out.tangent.numel() else torch.zeros((), device=device)
        metrics["normal_norm"] = out.normal.flatten(1).norm(dim=1).mean().detach() if out.normal.numel() else torch.zeros((), device=device)
        return DiffusionLossOutput(loss=total, metrics=metrics)

    def branch_mode_for_step(self, t_index: int, sampling_cfg: Optional[dict]) -> str:
        if not sampling_cfg or not bool(sampling_cfg.get("stage_gated_sampling", False)):
            return "full"
        tau = t_index / max(float(self.timesteps - 1), 1.0)
        high = float(sampling_cfg.get("normal_only_high_noise_until", 0.88))
        low = float(sampling_cfg.get("normal_only_low_noise_below", -1.0))
        if tau >= high or (low >= 0 and tau <= low):
            return "normal_only"
        return "full"

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, guidance_scale: float = 1.0, branch_mode: str = "full") -> torch.Tensor:
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        pred = model.forward_with_cfg(x, t, y, guidance_scale=guidance_scale, branch_mode=branch_mode)
        eps = self.pred_to_eps(pred, x, t)
        model_mean = sqrt_recip_alphas_t * (x - betas_t * eps / sqrt_one_minus_alphas_cumprod_t)
        posterior_variance_t = extract(self.posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def ddim_step(self, model: nn.Module, x: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor, y: torch.Tensor, guidance_scale: float, branch_mode: str = "full") -> torch.Tensor:
        pred = model.forward_with_cfg(x, t, y, guidance_scale=guidance_scale, branch_mode=branch_mode)
        eps = self.pred_to_eps(pred, x, t)
        x0 = self.pred_to_x0(pred, x, t).clamp(-1, 1)
        a_next = extract(self.alphas_cumprod, t_next.clamp_min(0), x.shape)
        next_x = torch.sqrt(a_next) * x0 + torch.sqrt((1.0 - a_next).clamp_min(0.0)) * eps
        final_mask = (t_next < 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return final_mask * x0 + (1.0 - final_mask) * next_x

    @torch.no_grad()
    def sample(self, model: nn.Module, shape: tuple[int, ...], y: torch.Tensor, guidance_scale: float = 1.0, device: torch.device | str = "cpu", sampling_cfg: Optional[dict] = None) -> torch.Tensor:
        cfg = sampling_cfg or {}
        steps = int(cfg.get("steps", self.timesteps))
        sampler = str(cfg.get("sampler", "ddim" if steps < self.timesteps else "ddpm")).lower()
        x = torch.randn(shape, device=device)
        if sampler == "ddpm" and steps >= self.timesteps:
            for i in reversed(range(0, self.timesteps)):
                t = torch.full((shape[0],), i, device=device, dtype=torch.long)
                mode = self.branch_mode_for_step(i, cfg)
                x = self.p_sample(model, x, t, y, guidance_scale=guidance_scale, branch_mode=mode)
            return x.clamp(-1, 1)
        # Deterministic strided DDIM sampler. `sampling.steps` now always has effect.
        times = torch.linspace(self.timesteps - 1, 0, steps, device=device).long()
        next_times = torch.cat([times[1:], torch.full((1,), -1, device=device, dtype=torch.long)])
        for i, j in zip(times.tolist(), next_times.tolist()):
            t = torch.full((shape[0],), int(i), device=device, dtype=torch.long)
            t_next = torch.full((shape[0],), int(j), device=device, dtype=torch.long)
            mode = self.branch_mode_for_step(int(i), cfg)
            x = self.ddim_step(model, x, t, t_next, y, guidance_scale=guidance_scale, branch_mode=mode)
        return x.clamp(-1, 1)


class RectifiedFlow:
    def __init__(self, timesteps: int = 1000):
        self.timesteps = int(timesteps)

    def to(self, device: torch.device | str) -> "RectifiedFlow":
        return self

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        tau = (t.float() / max(float(self.timesteps - 1), 1.0)).reshape(-1, *((1,) * (x_start.ndim - 1)))
        return (1.0 - tau) * x_start + tau * noise

    def pred_to_x0(self, pred: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tau = (t.float() / max(float(self.timesteps - 1), 1.0)).reshape(-1, *((1,) * (x_t.ndim - 1)))
        return x_t - tau * pred

    def training_losses(self, model: nn.Module, x_start: torch.Tensor, y: torch.Tensor, loss_cfg: dict) -> DiffusionLossOutput:
        b = x_start.shape[0]
        device = x_start.device
        t = torch.randint(0, self.timesteps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        target = noise - x_start
        out = model(x_t, t, y)
        pred_loss = F.mse_loss(out.pred, target)
        # Minimal duplicated decomposition with RF x0 contraction.
        gd = GaussianDiffusion(timesteps=self.timesteps, beta_schedule="linear", prediction_type="velocity").to(device)
        gd.pred_to_x0 = self.pred_to_x0  # type: ignore[method-assign]
        losses = gd._branch_losses(model, x_t, t, y, target, x_start, out, loss_cfg)
        total = float(loss_cfg.get("pred_weight", 1.0)) * pred_loss
        weights = {
            "orth_loss": "orth_weight", "branch_loss": "branch_weight", "normal_contraction": "normal_contraction_weight",
            "x0_contraction_loss": "x0_contraction_weight", "decorrelation": "decorrelation_weight",
            "tangent_proxy_loss": "tangent_proxy_weight", "same_class_proxy_loss": "same_class_proxy_weight",
            "normal_proxy_suppression": "normal_proxy_suppression_weight", "normal_only_loss": "normal_only_weight",
            "tangent_only_loss": "tangent_only_weight", "normal_class_sensitivity": "normal_class_sensitivity_weight",
            "tangent_l2": "tangent_l2_weight", "normal_l2": "normal_l2_weight",
        }
        for name, wname in weights.items():
            total = total + float(loss_cfg.get(wname, 0.0)) * losses[name]
        metrics = {"loss": total.detach(), "pred_loss": pred_loss.detach()}
        for k, v in losses.items():
            metrics[k] = v.detach()
        metrics["tangent_norm"] = out.tangent.flatten(1).norm(dim=1).mean().detach() if out.tangent.numel() else torch.zeros((), device=device)
        metrics["normal_norm"] = out.normal.flatten(1).norm(dim=1).mean().detach() if out.normal.numel() else torch.zeros((), device=device)
        return DiffusionLossOutput(loss=total, metrics=metrics)

    def branch_mode_for_tau(self, tau: float, cfg: Optional[dict]) -> str:
        if not cfg or not bool(cfg.get("stage_gated_sampling", False)):
            return "full"
        high = float(cfg.get("normal_only_high_noise_until", 0.88))
        low = float(cfg.get("normal_only_low_noise_below", -1.0))
        if tau >= high or (low >= 0 and tau <= low):
            return "normal_only"
        return "full"

    @torch.no_grad()
    def sample(self, model: nn.Module, shape: tuple[int, ...], y: torch.Tensor, guidance_scale: float = 1.0, device: torch.device | str = "cpu", sampling_cfg: Optional[dict] = None) -> torch.Tensor:
        steps = int((sampling_cfg or {}).get("steps", self.timesteps))
        x = torch.randn(shape, device=device)
        for i in reversed(range(steps)):
            tau = (i + 1) / float(steps)
            t = torch.full((shape[0],), tau * (self.timesteps - 1), device=device)
            mode = self.branch_mode_for_tau(tau, sampling_cfg)
            v = model.forward_with_cfg(x, t, y, guidance_scale=guidance_scale, branch_mode=mode)
            x = x - (1.0 / steps) * v
        return x.clamp(-1, 1)


def build_diffusion(cfg: Dict):
    d = cfg["diffusion"]
    process = str(d.get("process", "ddpm")).lower()
    if process in {"rectified_flow", "flow", "rf"}:
        return RectifiedFlow(timesteps=int(d.get("timesteps", 1000)))
    return GaussianDiffusion(
        timesteps=int(d.get("timesteps", 1000)),
        beta_schedule=str(d.get("beta_schedule", "cosine")),
        prediction_type=str(d.get("prediction_type", "velocity")),
    )
