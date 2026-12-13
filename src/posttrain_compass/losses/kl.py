"""Token-level KL divergence estimators (Schulman's k1, k2, k3).

Reference:
    John Schulman, "Approximating KL Divergence" (http://joschu.net/blog/kl-approx.html)

Notation:
    Let x_t ~ pi_theta( . | context_t ).
    log_pi:  log pi_theta(x_t)  with shape (B, T)
    log_ref: log pi_ref(x_t)    with shape (B, T)
    log_r = log_ref - log_pi = log(pi_ref / pi_theta), r = exp(log_r) = pi_ref / pi_theta.
"""

from __future__ import annotations

from typing import Literal

import torch

KLEstimatorType = Literal["k1", "k2", "k3"]


def compute_approx_kl(
    log_pi: torch.Tensor,
    log_ref: torch.Tensor,
    estimator: KLEstimatorType = "k3",
    clamp_log_ratio: float = 20.0,
) -> torch.Tensor:
    """Compute per-token approximate KL(pi_theta || pi_ref).

    Args:
        log_pi: Log-probabilities under current policy pi_theta, shape (B, T).
        log_ref: Log-probabilities under reference policy pi_ref, shape (B, T).
        estimator:
            - "k1": log_pi - log_ref = -log_r (unbiased, high variance, can be negative!
                    Often used inside reward shaping r_t - beta * k1).
            - "k2": 0.5 * (log_pi - log_ref)^2 (non-negative, slightly biased, smooth gradient).
            - "k3": (r - 1) - log_r where r = pi_ref / pi_theta (unbiased AND strictly >= 0!
                    Used directly in the loss by DeepSeekMath / GRPO).
        clamp_log_ratio: Clamp log(pi_ref / pi_theta) to avoid exp() overflow during instability.

    Returns:
        Per-token KL tensor of shape (B, T).
    """
    log_ratio_ref_over_pi = (log_ref - log_pi).clamp(min=-clamp_log_ratio, max=clamp_log_ratio)

    if estimator == "k1":
        return -log_ratio_ref_over_pi
    if estimator == "k2":
        return 0.5 * (log_ratio_ref_over_pi ** 2)
    if estimator == "k3":
        ratio_ref_over_pi = torch.exp(log_ratio_ref_over_pi)
        return (ratio_ref_over_pi - 1.0) - log_ratio_ref_over_pi

    raise ValueError(f"Unsupported KL estimator: {estimator!r}. Choose from 'k1', 'k2', 'k3'.")
