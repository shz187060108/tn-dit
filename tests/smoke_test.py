from __future__ import annotations

from pathlib import Path
import sys
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tn_dit.models import build_model
from tn_dit.diffusion import build_diffusion
from tn_dit.utils.config import load_config
from tn_dit.utils.seed import seed_everything


def _tiny_cfg(name: str = "tn_dit_tiny.yaml"):
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / name
    cfg = load_config(cfg_path)
    cfg["data"]["image_size"] = 16
    cfg["model"]["image_size"] = 16
    cfg["model"]["hidden_dim"] = 32
    cfg["model"]["depth"] = 1
    cfg["model"]["num_heads"] = 4
    cfg["model"]["normal_channels"] = 16
    cfg["model"]["tangent_rank"] = 2
    cfg["model"]["qr_orthonormalize"] = False
    cfg["model"]["orthonormalize_mode"] = "none"
    cfg["diffusion"]["timesteps"] = 2
    cfg["sampling"]["steps"] = 2
    cfg["loss"]["tangent_proxy_weight"] = 0.0
    cfg["loss"]["same_class_proxy_weight"] = 0.0
    cfg["loss"]["normal_class_sensitivity_weight"] = 0.0
    cfg["loss"]["normal_only_weight"] = 0.0
    cfg["loss"]["tangent_only_weight"] = 0.0
    return cfg


def _one_step(cfg: dict) -> None:
    print("running", cfg["experiment"]["name"], flush=True)
    seed_everything(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    diffusion = build_diffusion(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    size = int(cfg["model"].get("image_size", 16))
    x = torch.randn(2, 3, size, size, device=device).clamp(-1, 1)
    y = torch.tensor([0, 1], device=device)
    with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
        loss_out = diffusion.training_losses(model, x, y, cfg.get("loss", {}))
    print("backward", flush=True)
    scaler.scale(loss_out.loss).backward()
    scaler.step(opt)
    scaler.update()
    print("sample", flush=True)

    assert torch.isfinite(loss_out.loss).item(), "loss is not finite"
    assert torch.isfinite(loss_out.metrics["pred_raw_loss"]).item(), "raw prediction loss is not finite"
    assert 0.0 < loss_out.metrics["min_snr_weight"].item() <= 1.0
    with torch.no_grad():
        t = torch.tensor([0, 1], device=device)
        full = model(x, t, y, branch_mode="full")
        tangent = model(x, t, y, branch_mode="tangent_only")
        normal = model(x, t, y, branch_mode="normal_only")
        assert full.pred.shape == x.shape
        assert tangent.pred.shape == x.shape
        assert normal.pred.shape == x.shape
        dot = (full.tangent.flatten(1) * full.normal.flatten(1)).sum(dim=1)
        norm_product = full.tangent.flatten(1).norm(dim=1) * full.normal.flatten(1).norm(dim=1)
        assert torch.all(dot.abs() <= 1e-4 * norm_product.clamp_min(1.0)), "branches are not orthogonal"
        samples = diffusion.sample(model, (4, 3, size, size), torch.arange(4, device=device) % 10, device=device, sampling_cfg=cfg.get("sampling", {}))
    assert samples.shape == (4, 3, size, size)


def run_smoke() -> None:
    _one_step(_tiny_cfg("tn_dit_tiny.yaml"))
    # Rectified-flow loss is covered by the same interface and can be run with
    # configs/tn_dit_tiny_flow.yaml; the smoke test keeps runtime short.
    cfg = _tiny_cfg("baseline_dit_tiny.yaml")
    cfg["loss"]["min_snr_gamma"] = 5.0
    _one_step(cfg)
    print("smoke test passed")


if __name__ == "__main__":
    run_smoke()
