from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from cleanfid import fid
from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.config import load_config
from tn_dit.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images and compute clean FID/KID on CIFAR-10.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-images", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--full-path", action="store_true")
    parser.add_argument("--route-high-threshold", type=float, default=None)
    parser.add_argument("--route-low-threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--keep-images", action="store_true")
    parser.add_argument("--skip-kid", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    model = build_model(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("ema", state["model"]))
    model.eval()
    diffusion = build_diffusion(cfg).to(device)

    sampling_cfg = dict(cfg.get("sampling", {}))
    if args.sampling_steps is not None:
        sampling_cfg["steps"] = args.sampling_steps
    if args.full_path:
        sampling_cfg["stage_gated_sampling"] = False
    if args.route_high_threshold is not None:
        sampling_cfg["stage_gated_sampling"] = True
        sampling_cfg["normal_only_high_noise_until"] = args.route_high_threshold
    if args.route_low_threshold is not None:
        sampling_cfg["normal_only_low_noise_below"] = args.route_low_threshold
    guidance = args.guidance_scale
    if guidance is None:
        guidance = float(sampling_cfg.get("guidance_scale", 1.0))

    mode = "full" if args.full_path else "routed"
    steps = int(sampling_cfg.get("steps", diffusion.timesteps))
    output_dir = Path(cfg["experiment"]["output_dir"])
    guidance_tag = str(guidance).replace(".", "p")
    route_tag = ""
    if mode == "routed":
        high_tag = str(sampling_cfg.get("normal_only_high_noise_until", "none")).replace(".", "p")
        low_tag = str(sampling_cfg.get("normal_only_low_noise_below", "none")).replace(".", "p")
        route_tag = f"_high{high_tag}_low{low_tag}"
    run_tag = f"{mode}{route_tag}_g{guidance_tag}_{steps}step_{args.num_images}"
    image_dir = output_dir / f"fid_images_{run_tag}"
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True)

    generated = 0
    start = time.perf_counter()
    progress = tqdm(total=args.num_images, desc=f"generate-{mode}", dynamic_ncols=True)
    with torch.no_grad():
        while generated < args.num_images:
            batch = min(args.batch_size, args.num_images - generated)
            labels = torch.arange(generated, generated + batch, device=device) % int(cfg["model"].get("num_classes", 10))
            samples = diffusion.sample(
                model,
                (batch, int(cfg["model"].get("in_channels", 3)), int(cfg["model"].get("image_size", 32)), int(cfg["model"].get("image_size", 32))),
                labels,
                guidance_scale=guidance,
                device=device,
                sampling_cfg=sampling_cfg,
            )
            samples = (samples.clamp(-1, 1) + 1) * 0.5
            for index, image in enumerate(samples):
                save_image(image, image_dir / f"{generated + index:06d}.png")
            generated += batch
            progress.update(batch)
    progress.close()
    generation_seconds = time.perf_counter() - start

    score_fid = fid.compute_fid(
        str(image_dir),
        dataset_name="cifar10",
        dataset_res=32,
        dataset_split="test",
        mode="clean",
        device=device,
        num_workers=0,
        batch_size=64,
        use_dataparallel=False,
    )
    score_kid = None
    kid_error = None
    if not args.skip_kid:
        try:
            score_kid = fid.compute_kid(
                str(image_dir),
                dataset_name="cifar10",
                dataset_res=32,
                dataset_split="test",
                mode="clean",
                device=device,
                num_workers=0,
                batch_size=64,
                use_dataparallel=False,
            )
        except Exception as exc:
            kid_error = f"{type(exc).__name__}: {exc}"
    metrics = {
        "fid": float(score_fid),
        "kid": None if score_kid is None else float(score_kid),
        "kid_error": kid_error,
        "num_images": args.num_images,
        "sampling_steps": steps,
        "guidance_scale": guidance,
        "path": mode,
        "route_high_threshold": sampling_cfg.get("normal_only_high_noise_until"),
        "route_low_threshold": sampling_cfg.get("normal_only_low_noise_below"),
        "generation_seconds": generation_seconds,
        "images_per_second": args.num_images / generation_seconds,
    }
    metrics_path = output_dir / f"fid_{run_tag}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    if not args.keep_images:
        shutil.rmtree(image_dir)


if __name__ == "__main__":
    main()
