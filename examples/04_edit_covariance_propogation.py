from __future__ import annotations

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import BaseEstimator, SetupContext
from whestbench.domain import MLP

_VAR_RESCALE_THRESHOLD = 1e100


class Estimator(BaseEstimator):
    """Diagonal covariance propagation estimator for ReLU MLPs.

    Tracks:
        mu  = E[h]
        var = diag(Cov[h])

    This is cheaper than full covariance propagation because it avoids
    storing and multiplying the full covariance matrix.
    """

    def __init__(self) -> None:
        self._setup_rng = None

    def setup(self, ctx: SetupContext) -> None:
        self._setup_rng = fnp.random.default_rng(ctx.seed)

    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        _rng = fnp.random.default_rng(mlp.seed)
        _ = _rng
        _ = budget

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


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from local_engine import build_mlp, compare_against_monte_carlo

    mlp = build_mlp(width=256, depth=8, seed=0)
    compare_against_monte_carlo(Estimator(), mlp)