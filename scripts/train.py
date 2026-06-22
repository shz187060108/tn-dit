from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import time
import math
import torch
import yaml
from torch import optim
from tqdm import tqdm

from tn_dit.data import build_dataloader, prepare_images
from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.config import load_config, save_config
from tn_dit.utils.seed import seed_everything
from tn_dit.utils.ema import EMA
from tn_dit.utils.checkpoint import save_checkpoint
from tn_dit.utils.meter import MeterDict
from tn_dit.utils.images import save_image_grid


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def apply_overrides(cfg: dict, overrides: list[str]) -> None:
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must be key=value, got: {override}")
        path, raw_value = override.split("=", 1)
        value = yaml.safe_load(raw_value)
        cursor = cfg
        parts = path.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value


def build_lr_scheduler(optimizer: optim.Optimizer, cfg: dict, total_steps: int):
    warmup_steps = int(cfg["training"].get("warmup_steps", 0))
    min_lr_ratio = float(cfg["training"].get("min_lr_ratio", 0.1))
    schedule = str(cfg["training"].get("lr_schedule", "constant")).lower()

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max((step + 1) / warmup_steps, 1e-8)
        if schedule == "constant":
            return 1.0
        if schedule != "cosine":
            raise ValueError(f"Unknown lr_schedule: {schedule}")
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config)
    apply_overrides(cfg, args.overrides)
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.steps is not None:
        cfg["training"]["steps"] = args.steps
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    seed_everything(int(cfg["experiment"].get("seed", 42)))

    output_dir = Path(cfg["experiment"]["output_dir"])
    ckpt_dir = output_dir / "checkpoints"
    sample_dir = output_dir / "samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    dataloader = build_dataloader(cfg, shuffle=True)
    data_iter = cycle(dataloader)

    model = build_model(cfg).to(device)
    diffusion = build_diffusion(cfg).to(device)
    ema = EMA(model, decay=float(cfg["training"].get("ema_decay", 0.9999)))

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("lr", 1e-4)),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["training"].get("amp", False)) and device.type == "cuda")
    steps = int(cfg["training"].get("steps", 100000))
    scheduler = build_lr_scheduler(optimizer, cfg, steps)

    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if "ema" in state:
            ema.load_state_dict(state["ema"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start_step = int(state.get("step", 0))

    log_every = int(cfg["training"].get("log_every", 100))
    save_every = int(cfg["training"].get("save_every", 5000))
    grad_clip = float(cfg["training"].get("grad_clip", 1.0))
    meters = MeterDict()
    metrics_path = output_dir / "metrics.csv"
    metrics_header_written = metrics_path.exists() and metrics_path.stat().st_size > 0

    progress = tqdm(
        range(start_step + 1, steps + 1),
        desc="train",
        dynamic_ncols=True,
        disable=args.disable_progress,
    )
    model.train()
    last_time = time.time()

    for step in progress:
        x, y = next(data_iter)
        x = prepare_images(x, device)
        y = y.to(device, non_blocking=True).long()
        if bool(cfg["data"].get("random_horizontal_flip", False)):
            flip = torch.rand(x.shape[0], device=device) < 0.5
            x[flip] = torch.flip(x[flip], dims=(-1,))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
            loss_out = diffusion.training_losses(model, x, y, cfg.get("loss", {}))
        scaler.scale(loss_out.loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)

        meters.update({k: v.item() for k, v in loss_out.metrics.items()}, n=x.shape[0])

        if step % log_every == 0:
            avgs = meters.averages()
            elapsed = time.time() - last_time
            avgs["step_time_ms"] = elapsed * 1000.0 / log_every
            avgs["images_per_sec"] = log_every * x.shape[0] / max(elapsed, 1e-8)
            avgs["lr"] = optimizer.param_groups[0]["lr"]
            msg = " ".join([f"{k}={v:.4f}" for k, v in avgs.items()])
            progress.set_postfix_str(f"{msg} sec/{log_every}={elapsed:.1f}")
            row = {"step": step, **avgs}
            with metrics_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not metrics_header_written:
                    writer.writeheader()
                    metrics_header_written = True
                writer.writerow(row)
            meters.reset()
            last_time = time.time()

        if step % save_every == 0 or step == steps:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            state = {
                "step": step,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": cfg,
            }
            save_checkpoint(state, ckpt_dir / f"step_{step:08d}.pt")
            save_checkpoint(state, ckpt_dir / "latest.pt")

            ema_model = ema.ema_model.to(device).eval()
            n = min(16, int(cfg["sampling"].get("num_images", 16)))
            labels = torch.arange(n, device=device) % int(cfg["model"].get("num_classes", 10))
            with torch.no_grad():
                samples = diffusion.sample(
                    ema_model,
                    shape=(n, int(cfg["model"].get("in_channels", 3)), int(cfg["model"].get("image_size", 32)), int(cfg["model"].get("image_size", 32))),
                    y=labels,
                    guidance_scale=float(cfg["sampling"].get("guidance_scale", 1.0)),
                    device=device,
                    sampling_cfg=cfg.get("sampling", {}),
                )
            save_image_grid(samples, sample_dir / f"sample_step_{step:08d}.png", nrow=int(n ** 0.5))
            model.train()


if __name__ == "__main__":
    main()
