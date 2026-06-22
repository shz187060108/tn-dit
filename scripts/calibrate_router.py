from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import optim
from tqdm import tqdm

from tn_dit.data import build_dataloader, prepare_images
from tn_dit.diffusion import build_diffusion
from tn_dit.models import build_model
from tn_dit.utils.checkpoint import save_checkpoint
from tn_dit.utils.config import load_config, save_config
from tn_dit.utils.seed import seed_everything


def cycle(loader):
    while True:
        yield from loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-train the cheap router against a frozen full-path teacher.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--high-threshold", type=float, default=0.8)
    parser.add_argument("--high-fraction", type=float, default=0.5)
    parser.add_argument("--anchor-weight", type=float, default=0.25)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["experiment"]["output_dir"] = args.output_dir
    cfg.setdefault("calibration", {}).update({
        "steps": args.steps,
        "lr": args.lr,
        "high_threshold": args.high_threshold,
        "high_fraction": args.high_fraction,
        "anchor_weight": args.anchor_weight,
    })
    seed_everything(int(cfg["experiment"].get("seed", 42)) + 2000)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    teacher = build_model(cfg).to(device)
    teacher.load_state_dict(state.get("ema", state["model"]))
    teacher.eval()
    student = deepcopy(teacher).train()
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    for parameter in student.normal.parameters():
        parameter.requires_grad_(True)

    diffusion = build_diffusion(cfg).to(device)
    loader = cycle(build_dataloader(cfg, shuffle=True, train=True))
    optimizer = optim.AdamW(student.normal.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    high_start = int(round(args.high_threshold * (diffusion.timesteps - 1)))

    progress = tqdm(range(1, args.steps + 1), desc="calibrate-router", dynamic_ncols=True)
    for step in progress:
        x0, y = next(loader)
        x0 = prepare_images(x0, device)
        y = y.to(device, non_blocking=True).long()
        batch = x0.shape[0]
        high_count = min(batch, max(1, int(round(batch * args.high_fraction))))
        t = torch.empty(batch, device=device, dtype=torch.long)
        t[:high_count] = torch.randint(high_start, diffusion.timesteps, (high_count,), device=device)
        if high_count < batch:
            t[high_count:] = torch.randint(0, max(high_start, 1), (batch - high_count,), device=device)
        permutation = torch.randperm(batch, device=device)
        t = t[permutation]
        noise = torch.randn_like(x0)
        xt = diffusion.q_sample(x0, t, noise)
        high_mask = t >= high_start

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
            teacher_out = teacher(xt, t, y)
            target = torch.where(
                high_mask[:, None, None, None],
                teacher_out.pred,
                teacher_out.raw_normal,
            )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
            student_normal = student(xt, t, y, branch_mode="normal_only").pred
            per_image = (student_normal - target).pow(2).mean(dim=(1, 2, 3))
            high_loss = per_image[high_mask].mean()
            low_loss = per_image[~high_mask].mean() if (~high_mask).any() else per_image.new_zeros(())
            loss = high_loss + args.anchor_weight * low_loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 50 == 0:
            progress.set_postfix(
                loss=f"{loss.item():.5f}",
                high=f"{high_loss.item():.5f}",
                anchor=f"{low_loss.item():.5f}",
            )

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")
    calibrated_state = {
        "step": int(state.get("step", 0)),
        "model": student.state_dict(),
        "ema": student.state_dict(),
        "config": cfg,
        "calibration": cfg["calibration"],
    }
    save_checkpoint(calibrated_state, checkpoint_dir / "latest.pt")
    print(f"saved calibrated router to {checkpoint_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
