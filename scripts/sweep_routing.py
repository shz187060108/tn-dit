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


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep high-noise-only routing thresholds.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.9, 0.8, 0.75, 0.7, 0.6])
    parser.add_argument("--batches", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"].get("seed", 42)) + 1000)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("ema", state["model"]))
    model.eval()
    diffusion = build_diffusion(cfg).to(device)
    loader = build_dataloader(cfg, shuffle=False, train=False)
    generator = torch.Generator(device=device).manual_seed(12345)

    full_sum = 0.0
    routed_sums = {threshold: 0.0 for threshold in args.thresholds}
    routed_counts = {threshold: 0 for threshold in args.thresholds}
    count = 0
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
            full_error = (out.pred - target).pow(2).mean(dim=(1, 2, 3))
            normal_error = (out.raw_normal - target).pow(2).mean(dim=(1, 2, 3))
            tau = t.float() / max(float(diffusion.timesteps - 1), 1.0)
            full_sum += full_error.sum().item()
            count += x0.shape[0]
            for threshold in args.thresholds:
                cheap = tau >= threshold
                routed_error = torch.where(cheap, normal_error, full_error)
                routed_sums[threshold] += routed_error.sum().item()
                routed_counts[threshold] += int(cheap.sum().item())

    results = {
        "full_mse": full_sum / count,
        "num_images": count,
        "routes": [
            {
                "high_noise_threshold": threshold,
                "cheap_fraction_observed": routed_counts[threshold] / count,
                "routed_mse": routed_sums[threshold] / count,
            }
            for threshold in args.thresholds
        ],
    }
    output = Path(cfg["experiment"]["output_dir"]) / "routing_sweep.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
