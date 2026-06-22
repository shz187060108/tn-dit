from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from tn_dit.data import build_dataloader, prepare_images
from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.config import load_config
from tn_dit.utils.seed import seed_everything


def squared_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).pow(2).mean(dim=(1, 2, 3))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate denoising risk by noise regime.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"].get("seed", 42)) + 1000)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["ema"] if args.use_ema and "ema" in state else state["model"])
    model.eval()
    diffusion = build_diffusion(cfg).to(device)
    loader = build_dataloader(cfg, shuffle=False, train=False)

    sampling_cfg = cfg.get("sampling", {})
    high = float(sampling_cfg.get("normal_only_high_noise_until", 1.0))
    low = float(sampling_cfg.get("normal_only_low_noise_below", -1.0))
    is_tn = str(cfg["model"].get("architecture", "tn_dit")).lower() == "tn_dit"

    sums = {
        "full_mse": 0.0,
        "routed_mse": 0.0,
        "normal_mse": 0.0,
        "tangent_mse": 0.0,
        "orthogonality_abs_cos": 0.0,
    }
    regime_sums = {name: {"full": 0.0, "routed": 0.0, "count": 0} for name in ("low", "mid", "high")}
    count = 0

    generator = torch.Generator(device=device).manual_seed(12345)
    with torch.no_grad():
        for batch_idx, (x0, y) in enumerate(loader):
            if batch_idx >= args.batches:
                break
            x0 = prepare_images(x0, device)
            y = y.to(device, non_blocking=True).long()
            t = torch.randint(0, diffusion.timesteps, (x0.shape[0],), device=device, generator=generator)
            noise = torch.randn(x0.shape, device=device, dtype=x0.dtype, generator=generator)
            xt = diffusion.q_sample(x0, t, noise)
            target = diffusion.target(x0, t, noise)
            out = model(xt, t, y)

            if is_tn:
                tau = t.float() / max(float(diffusion.timesteps - 1), 1.0)
                cheap_mask = tau >= high
                if low >= 0:
                    cheap_mask = cheap_mask | (tau <= low)
                routed = torch.where(cheap_mask[:, None, None, None], out.raw_normal, out.pred)
                normal = out.raw_normal
                tangent = out.tangent
                dot = (out.normal.flatten(1) * tangent.flatten(1)).sum(dim=1).abs()
                denom = out.normal.flatten(1).norm(dim=1) * tangent.flatten(1).norm(dim=1)
                orth = dot / denom.clamp_min(1e-8)
            else:
                routed = normal = tangent = out.pred
                orth = torch.zeros(x0.shape[0], device=device)

            full_err = squared_error(out.pred, target)
            routed_err = squared_error(routed, target)
            sums["full_mse"] += full_err.sum().item()
            sums["routed_mse"] += routed_err.sum().item()
            sums["normal_mse"] += squared_error(normal, target).sum().item()
            sums["tangent_mse"] += squared_error(tangent, target).sum().item()
            sums["orthogonality_abs_cos"] += orth.sum().item()
            count += x0.shape[0]

            tau = t.float() / max(float(diffusion.timesteps - 1), 1.0)
            masks = {"low": tau <= 0.25, "mid": (tau > 0.25) & (tau < 0.75), "high": tau >= 0.75}
            for name, mask in masks.items():
                n = int(mask.sum().item())
                if n:
                    regime_sums[name]["full"] += full_err[mask].sum().item()
                    regime_sums[name]["routed"] += routed_err[mask].sum().item()
                    regime_sums[name]["count"] += n

    metrics = {key: value / max(count, 1) for key, value in sums.items()}
    metrics["num_images"] = count
    metrics["regimes"] = {
        name: {
            "full_mse": values["full"] / max(values["count"], 1),
            "routed_mse": values["routed"] / max(values["count"], 1),
            "num_images": values["count"],
        }
        for name, values in regime_sums.items()
    }
    output_dir = Path(cfg["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "denoising_eval.json"
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved {output}")


if __name__ == "__main__":
    main()
