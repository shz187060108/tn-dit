from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import time
import torch

from tn_dit.models import build_model
from tn_dit.diffusion import build_diffusion
from tn_dit.utils.config import load_config


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description="Parameter and latency sanity comparison for TN-DiT and baseline configs.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("config,architecture,params_m,full_forward_ms,normal_only_ms,tangent_only_ms,routed_estimate_ms,loss")
    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        model = build_model(cfg).to(device).eval()
        diffusion = build_diffusion(cfg).to(device)
        c = int(cfg["model"].get("in_channels", 3)); s = int(cfg["model"].get("image_size", 32))
        num_classes = int(cfg["model"].get("num_classes", 10))
        x = torch.randn(args.batch_size, c, s, s, device=device)
        y = torch.arange(args.batch_size, device=device) % num_classes
        t = torch.randint(0, diffusion.timesteps, (args.batch_size,), device=device)
        with torch.no_grad():
            for _ in range(3):
                _ = model(x, t, y)
            if device.type == "cuda": torch.cuda.synchronize()
            def bench(mode: str) -> float:
                if device.type == "cuda": torch.cuda.synchronize()
                start = time.time()
                for _ in range(args.iters):
                    _ = model(x, t, y, branch_mode=mode)
                if device.type == "cuda": torch.cuda.synchronize()
                return (time.time() - start) * 1000.0 / args.iters
            ms_full = bench("full")
            try:
                ms_normal = bench("normal_only")
                ms_tangent = bench("tangent_only")
            except Exception:
                ms_normal = ms_full
                ms_tangent = ms_full
            sampling_cfg = cfg.get("sampling", {})
            architecture = str(cfg["model"].get("architecture", "tn_dit")).lower()
            if bool(sampling_cfg.get("stage_gated_sampling", False)) and architecture == "tn_dit":
                high = float(sampling_cfg.get("normal_only_high_noise_until", 1.0))
                low = float(sampling_cfg.get("normal_only_low_noise_below", -1.0))
                cheap_fraction = max(0.0, 1.0 - high)
                if low >= 0:
                    cheap_fraction += min(1.0, low)
                cheap_fraction = min(1.0, cheap_fraction)
                routed_ms = cheap_fraction * ms_normal + (1.0 - cheap_fraction) * ms_full
            else:
                routed_ms = ms_full
            loss = diffusion.training_losses(model, x, y, cfg.get("loss", {})).loss.item()
        print(f"{Path(cfg_path).name},{cfg['model'].get('architecture','tn_dit')},{count_params(model)/1e6:.3f},{ms_full:.3f},{ms_normal:.3f},{ms_tangent:.3f},{routed_ms:.3f},{loss:.4f}")


if __name__ == "__main__":
    main()
