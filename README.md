# TN-DiT v3

TN-DiT is a lightweight routed diffusion Transformer that decomposes the
denoising field into a cheap label-free local/radial component and a low-rank
class-conditioned global component.

The v3 implementation replaces the previous parallel full-resolution branches
with:

- one shared patch stem;
- a depthwise patch-grid local path with a time-conditioned radial skip;
- a separable rank-\(K\) tangent chart built from spatial coordinates and patch atoms;
- an AMP-safe analytic projection between the two realized components;
- high/middle/low-noise routing that skips the Transformer where global semantics
  should be least necessary;
- a compact training objective that reuses one forward pass.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the mathematical design.

## Verified locally

On an RTX 4060 Laptop GPU with batch size 4, the same-parameter offline
configuration has roughly:

| model | parameters | full forward | cheap path | routed estimate |
|---|---:|---:|---:|---:|
| TN-DiT tiny | 0.286M | 2.57 ms | 0.95 ms | 1.52 ms |
| same-parameter DiT | 0.293M | 1.54 ms | — | 1.54 ms |
| larger plain DiT | 0.587M | 2.06 ms | — | 2.06 ms |

Latency depends on hardware and batch size. Run the comparison script on the
target device before making efficiency claims.

An end-to-end 50-step, batch-4 CFG benchmark measured approximately 104.6 ms
for routed TN-DiT and 105.9 ms for the same-parameter baseline. Laptop GPU timing
varies with power and thermal state.

## Offline same-parameter result

The bundled scikit-learn digits experiment requires no download. With one seed,
3,000 training steps and 320 held-out images:

| model | parameters | full denoising MSE | routed denoising MSE |
|---|---:|---:|---:|
| TN-DiT | 0.286M | 0.0925 | 0.1242 |
| plain DiT | 0.293M | 0.1584 | 0.1584 |

The routed TN result is about 21.6% lower in this falsification test. This is a
strong engineering signal, not a substitute for CIFAR-10 FID/KID and multi-seed
evaluation.

## Smoke test

```bash
conda run -n dl python tests/smoke_test.py
```

The test includes an AMP training step, branch-shape checks, exact-component
orthogonality and sampling.

## Compare parameters and latency

```bash
conda run -n dl python scripts/compare_models.py \
  --configs configs/tn_dit_tiny.yaml \
            configs/baseline_dit_tiny.yaml \
            configs/baseline_dit_tiny_sameparam.yaml \
  --batch-size 4 --iters 100
```

## Short CIFAR-10 falsification run

Train both same-size models:

```bash
conda run -n dl python scripts/train.py --config configs/tn_dit_cifar10_quick.yaml
conda run -n dl python scripts/train.py --config configs/baseline_dit_cifar10_quick.yaml
```

Evaluate test-set denoising risk by noise regime:

```bash
conda run -n dl python scripts/evaluate_denoising.py \
  --config configs/tn_dit_cifar10_quick.yaml \
  --checkpoint outputs/tn_dit_cifar10_quick/checkpoints/latest.pt
```

Training metrics are appended to `metrics.csv` in each output directory.

## Fully offline falsification run

```bash
conda run -n dl python scripts/train.py --config configs/tn_dit_digits_quick.yaml
conda run -n dl python scripts/train.py --config configs/baseline_dit_digits_quick.yaml
```

End-to-end sampler benchmark:

```bash
conda run -n dl python scripts/benchmark_sampling.py \
  --configs configs/tn_dit_digits_quick.yaml \
            configs/baseline_dit_digits_quick.yaml \
  --batch-size 4 --repeats 4
```

## Full CIFAR-10 run

Use:

- `configs/tn_dit_cifar10.yaml`
- `configs/baseline_dit_cifar10_sameparam.yaml`

The models have approximately the same parameter count. Claims of superiority
should additionally use generated-sample metrics such as FID/KID and multiple
seeds; denoising MSE alone is not sufficient.
