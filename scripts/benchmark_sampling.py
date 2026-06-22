from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end sampler latency benchmark.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("config,params_m,sampling_steps,batch_size,median_sample_ms")
    for path in args.configs:
        cfg = load_config(path)
        model = build_model(cfg).to(device).eval()
        diffusion = build_diffusion(cfg).to(device)
        size = int(cfg["model"].get("image_size", 32))
        channels = int(cfg["model"].get("in_channels", 3))
        classes = int(cfg["model"].get("num_classes", 10))
        labels = torch.arange(args.batch_size, device=device) % classes
        times = []
        with torch.no_grad():
            for repeat in range(args.repeats + 1):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                diffusion.sample(
                    model,
                    (args.batch_size, channels, size, size),
                    labels,
                    guidance_scale=float(cfg.get("sampling", {}).get("guidance_scale", 1.0)),
                    device=device,
                    sampling_cfg=cfg.get("sampling", {}),
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if repeat > 0:
                    times.append((time.perf_counter() - start) * 1000.0)
        params = sum(parameter.numel() for parameter in model.parameters()) / 1e6
        steps = int(cfg.get("sampling", {}).get("steps", diffusion.timesteps))
        print(f"{Path(path).name},{params:.3f},{steps},{args.batch_size},{statistics.median(times):.3f}")


if __name__ == "__main__":
    main()
