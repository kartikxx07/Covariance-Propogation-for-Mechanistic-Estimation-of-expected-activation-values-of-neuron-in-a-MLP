"""Your estimator. Edit `predict()`. Run `python estimator.py` to iterate.

Stage 1 of the WhestBench ladder: just `flopscope` and the local engine. No CLI
knowledge required. Once `predict()` returns something interesting, climb to
Stage 2: `whest validate --estimator estimator.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import MLP, BaseEstimator


class Estimator(BaseEstimator):
    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        # TODO: replace this all-zeros baseline with your idea.
        _ = budget

        _VAR_RESCALE_THRESHOLD = 1e100
        width = mlp.width

        # Input x ~ N(0, I)
        mu = fnp.zeros(width)
        var = fnp.ones(width)

        log_scale = 0.0
        rows = []

        for w in mlp.weights:
            # Optional numerical stability rescaling
            max_var_np = float(fnp.max(var))

            if max_var_np > _VAR_RESCALE_THRESHOLD:
                s = float(fnp.sqrt(max_var_np))
                mu = mu / s
                var = var / (s * s)
                log_scale += float(fnp.log(s))

            # Linear layer:
            # z = W^T h
            #
            # Mean:
            # E[z] = W^T E[h]
            mu_pre = w.T @ mu

            # Diagonal covariance approximation:
            # Var[z_i] = sum_j W[j,i]^2 Var[h_j]
            var_pre = (w * w).T @ var
            var_pre = fnp.maximum(var_pre, 1e-12)

            sigma_pre = fnp.sqrt(var_pre)

            # alpha_i = mu_i / sigma_i
            alpha = mu_pre / sigma_pre

            phi_alpha = flops.stats.norm.pdf(alpha)
            Phi_alpha = flops.stats.norm.cdf(alpha)

            # ReLU mean:
            # E[ReLU(z)] = mu Phi(alpha) + sigma phi(alpha)
            mu = mu_pre * Phi_alpha + sigma_pre * phi_alpha

            # ReLU second moment:
            # E[ReLU(z)^2]
            ez2 = (
                (mu_pre * mu_pre + var_pre) * Phi_alpha
                + mu_pre * sigma_pre * phi_alpha
            )

            # ReLU variance:
            # Var[ReLU(z)] = E[ReLU(z)^2] - E[ReLU(z)]^2
            var = fnp.maximum(ez2 - mu * mu, 0.0)

            # Restore scale if rescaling was used
            scale_factor = float(fnp.exp(log_scale))
            rows.append(mu * scale_factor)
            
        return fnp.stack(rows, axis=0)


def _load_baseline(name: str) -> type[BaseEstimator]:
    """Load the `Estimator` class from `examples/<name>.py` or `examples/0N_<name>.py`."""
    examples_dir = Path(__file__).resolve().parent / "examples"
    candidates = [examples_dir / f"{name}.py", *examples_dir.glob(f"??_{name}.py")]
    for candidate in candidates:
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location(candidate.stem, candidate)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.Estimator
    raise SystemExit(
        f"\n[whest-starterkit] Could not find baseline `{name}` in examples/.\n"
        f"Available: {sorted(p.name for p in examples_dir.glob('*.py'))}\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iterate on your estimator locally.")
    parser.add_argument(
        "--baseline",
        default=None,
        help="Compare your estimator against an example: 'random', 'mean_propagation', "
        "or 'covariance_propagation'.",
    )
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from local_engine import build_mlp, compare_against_monte_carlo

    mlp = build_mlp(width=args.width, depth=args.depth, seed=args.seed)

    print("--- Your estimator ---")
    compare_against_monte_carlo(Estimator(), mlp)

    if args.baseline:
        baseline_cls = _load_baseline(args.baseline)
        print(f"\n--- Baseline: {args.baseline} ---")
        compare_against_monte_carlo(baseline_cls(), mlp)
