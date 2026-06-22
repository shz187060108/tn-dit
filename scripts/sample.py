from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.config import load_config
from tn_dit.utils.seed import seed_everything
from tn_dit.utils.images import save_image_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--use-ema", action="store_true", default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"].get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.use_ema and "ema" in state:
        model.load_state_dict(state["ema"])
    else:
        model.load_state_dict(state["model"])
    model.eval()

    diffusion = build_diffusion(cfg).to(device)
    n = args.num_images
    image_size = int(cfg["model"].get("image_size", 32))
    channels = int(cfg["model"].get("in_channels", 3))
    num_classes = int(cfg["model"].get("num_classes", 10))
    labels = torch.arange(n, device=device) % num_classes
    guidance = args.guidance_scale if args.guidance_scale is not None else float(cfg["sampling"].get("guidance_scale", 1.0))

    with torch.no_grad():
        samples = diffusion.sample(
            model,
            shape=(n, channels, image_size, image_size),
            y=labels,
            guidance_scale=guidance,
            device=device,
            sampling_cfg=cfg.get("sampling", {}),
        )
    output = Path(args.output) if args.output else Path(cfg["experiment"]["output_dir"]) / "samples" / "manual_sample.png"
    save_image_grid(samples, output, nrow=int(n ** 0.5))
    print(f"saved {output}")


if __name__ == "__main__":
    main()
