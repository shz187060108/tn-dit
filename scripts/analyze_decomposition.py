from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import csv
import torch
import matplotlib.pyplot as plt

from tn_dit.data import build_dataloader, prepare_images
from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.config import load_config
from tn_dit.utils.seed import seed_everything
from tn_dit.utils.images import save_image_grid


def fft_high_freq_ratio(x: torch.Tensor, cutoff: float = 0.35) -> torch.Tensor:
    spec = torch.fft.fftshift(torch.fft.fft2(x.float(), dim=(-2, -1)), dim=(-2, -1)).abs().pow(2)
    _, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij")
    rr = torch.sqrt(xx ** 2 + yy ** 2)
    mask = (rr >= cutoff).float()[None, None]
    return (spec * mask).sum(dim=(1, 2, 3)) / spec.sum(dim=(1, 2, 3)).clamp_min(1e-8)


def project_onto(x: torch.Tensor, basis: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    if basis.numel() == 0 or basis.shape[1] == 0:
        return torch.zeros_like(x)
    flat = x.flatten(1)
    u = basis.flatten(2)
    gram = torch.einsum("bkl,bml->bkm", u.float(), u.float())
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype).unsqueeze(0)
    rhs = torch.einsum("bkl,bl->bk", u.float(), flat.float()).unsqueeze(-1)
    coeff = torch.linalg.solve(gram + eps * eye, rhs).squeeze(-1).to(x.dtype)
    proj = torch.einsum("bk,bkl->bl", coeff, u.to(x.dtype))
    return proj.reshape_as(x)


def proxy_delta(x: torch.Tensor) -> torch.Tensor:
    # Deterministic one-pixel shift proxy for local tangent-like direction.
    return torch.roll(x, shifts=(1, 0), dims=(-2, -1)) - x


def forced_sampling_cfg(cfg: dict, mode: str) -> dict:
    out = {**cfg.get("sampling", {})}
    if mode == "full":
        out["stage_gated_sampling"] = False
    elif mode == "normal_only":
        out["stage_gated_sampling"] = True
        out["normal_only_high_noise_until"] = 0.0
        out["normal_only_low_noise_below"] = 1.0
    elif mode == "gated":
        out["stage_gated_sampling"] = True
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--use-ema", action="store_true", default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("ema", state["model"]) if args.use_ema else state["model"])
    model.eval()
    diffusion = build_diffusion(cfg).to(device)

    out_dir = Path(cfg["experiment"]["output_dir"]) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = args.num_images
    c = int(cfg["model"].get("in_channels", 3))
    s = int(cfg["model"].get("image_size", 32))
    num_classes = int(cfg["model"].get("num_classes", 10))
    try:
        loader = build_dataloader(cfg, shuffle=True)
        x0, y = next(iter(loader))
        x0 = prepare_images(x0[:n], device)
        y = y[:n].to(device).long() % num_classes
        n = x0.shape[0]
    except Exception:
        y = torch.arange(n, device=device) % num_classes
        x0 = torch.randn(n, c, s, s, device=device).clamp(-1, 1)

    t_values = torch.linspace(0, diffusion.timesteps - 1, steps=min(24, diffusion.timesteps), device=device).long()
    rows = []
    tangent_norms, normal_norms, total_norms = [], [], []
    tangent_hf, normal_hf = [], []
    class_tangent_sens, class_normal_sens = [], []
    capture_ratios = []

    with torch.no_grad():
        for t_scalar in t_values:
            t = torch.full((n,), int(t_scalar.item()), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)
            xt = diffusion.q_sample(x0, t, noise)
            out = model(xt, t, y)
            y_alt = (y + 1) % num_classes
            out_alt = model(xt, t, y_alt)

            tan_norm = out.tangent.flatten(1).norm(dim=1).mean().item()
            norm_norm = out.normal.flatten(1).norm(dim=1).mean().item()
            tot_norm = out.pred.flatten(1).norm(dim=1).mean().item()
            tangent_norms.append(tan_norm); normal_norms.append(norm_norm); total_norms.append(tot_norm)
            tangent_hf.append(fft_high_freq_ratio(out.tangent).mean().item())
            normal_hf.append(fft_high_freq_ratio(out.normal).mean().item())
            class_tangent_sens.append((out_alt.tangent - out.tangent).flatten(1).norm(dim=1).mean().item())
            class_normal_sens.append((out_alt.normal - out.normal).flatten(1).norm(dim=1).mean().item())
            if out.basis.numel() > 0:
                delta = proxy_delta(x0)
                proj = project_onto(delta, out.basis)
                cap = (proj.flatten(1).pow(2).sum(dim=1) / delta.flatten(1).pow(2).sum(dim=1).clamp_min(1e-8)).mean().item()
            else:
                cap = 0.0
            capture_ratios.append(cap)
            rows.append({
                "timestep": int(t_scalar.item()),
                "tangent_norm": tan_norm,
                "normal_norm": norm_norm,
                "total_norm": tot_norm,
                "tangent_high_freq_ratio": tangent_hf[-1],
                "normal_high_freq_ratio": normal_hf[-1],
                "class_tangent_sensitivity": class_tangent_sens[-1],
                "class_normal_sensitivity": class_normal_sens[-1],
                "tangent_proxy_capture": cap,
            })

        t_mid = torch.full((n,), diffusion.timesteps // 2, device=device, dtype=torch.long)
        xt = diffusion.q_sample(x0, t_mid, torch.randn_like(x0))
        out = model(xt, t_mid, y)
        out_tangent = model(xt, t_mid, y, branch_mode="tangent_only")
        out_normal = model(xt, t_mid, y, branch_mode="normal_only")

        save_image_grid(x0, out_dir / "clean_batch.png", nrow=max(1, int(n ** 0.5)))
        save_image_grid(xt, out_dir / "xt.png", nrow=max(1, int(n ** 0.5)))
        for name, comp in [("tangent_component", out.tangent), ("normal_component", out.normal), ("total_component", out.pred), ("tangent_only_pred", out_tangent.pred), ("normal_only_pred", out_normal.pred)]:
            vis = comp / (comp.abs().amax(dim=(1, 2, 3), keepdim=True) + 1e-6)
            save_image_grid(vis, out_dir / f"{name}.png", nrow=max(1, int(n ** 0.5)))

        if n >= 2:
            swapped = torch.cat([out.tangent[:1] + out.normal[1:2], out.tangent[1:2] + out.normal[:1]], dim=0)
            swapped = swapped / (swapped.abs().amax(dim=(1, 2, 3), keepdim=True) + 1e-6)
            save_image_grid(swapped, out_dir / "branch_swap_components.png", nrow=2)

        # Sampling mode comparison. These are qualitative diagnostics, not benchmark numbers.
        labels = torch.arange(min(n, 8), device=device) % num_classes
        shape = (labels.shape[0], c, s, s)
        full = diffusion.sample(model, shape, labels, device=device, guidance_scale=float(cfg.get("sampling", {}).get("guidance_scale", 1.0)), sampling_cfg=forced_sampling_cfg(cfg, "full"))
        gated = diffusion.sample(model, shape, labels, device=device, guidance_scale=float(cfg.get("sampling", {}).get("guidance_scale", 1.0)), sampling_cfg=forced_sampling_cfg(cfg, "gated"))
        normal_only_sample = diffusion.sample(model, shape, labels, device=device, guidance_scale=float(cfg.get("sampling", {}).get("guidance_scale", 1.0)), sampling_cfg=forced_sampling_cfg(cfg, "normal_only"))
        save_image_grid(full, out_dir / "sample_full.png", nrow=max(1, int(labels.shape[0] ** 0.5)))
        save_image_grid(gated, out_dir / "sample_stage_gated.png", nrow=max(1, int(labels.shape[0] ** 0.5)))
        save_image_grid(normal_only_sample, out_dir / "sample_normal_only_path.png", nrow=max(1, int(labels.shape[0] ** 0.5)))

    with open(out_dir / "decomposition_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    xs = [int(v.item()) for v in t_values]
    plots = [
        ("component_norms.png", [(tangent_norms, "tangent"), (normal_norms, "normal"), (total_norms, "total")], "mean component norm"),
        ("frequency_profile.png", [(tangent_hf, "tangent high-freq"), (normal_hf, "normal high-freq")], "high-frequency energy ratio"),
        ("class_sensitivity.png", [(class_tangent_sens, "tangent"), (class_normal_sens, "normal")], "change under class swap"),
        ("tangent_proxy_capture.png", [(capture_ratios, "proxy capture")], "fraction of proxy direction captured"),
    ]
    for filename, series, ylabel in plots:
        plt.figure(figsize=(7, 4))
        for ys, label in series:
            plt.plot(xs, ys, label=label)
        plt.xlabel("timestep")
        plt.ylabel(ylabel)
        plt.legend(); plt.tight_layout(); plt.savefig(out_dir / filename, dpi=160); plt.close()
    print(f"saved analysis to {out_dir}")


if __name__ == "__main__":
    main()
