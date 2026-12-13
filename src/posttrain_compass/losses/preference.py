"""Unified Offline & Online Preference Optimization Losses: DPO, IPO, SimPO, ORPO.

All inputs operate on pre-extracted token log-probabilities with explicit response masks so the
exact mathematical differences between DPO, IPO, SimPO, and ORPO are crystal clear in <120 lines.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

PreferenceMethod = Literal["dpo", "ipo", "simpo", "orpo"]


def _masked_sum_and_mean(
    token_logps: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mask_f = mask.to(token_logps.dtype)
    lengths = mask_f.sum(dim=-1).clamp(min=1.0)
    sum_logp = (token_logps * mask_f).sum(dim=-1)
    mean_logp = sum_logp / lengths
    return sum_logp, mean_logp


def compute_preference_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    ref_chosen_logps: torch.Tensor | None = None,
    ref_rejected_logps: torch.Tensor | None = None,
    method: PreferenceMethod = "dpo",
    beta: float = 0.1,
    simpo_gamma: float = 0.5,
    orpo_lambda: float = 0.2,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute preference alignment loss and rich diagnostic metrics.

    Args:
        policy_chosen_logps: Token log-probs of chosen response y_w under pi_theta, shape (B, T_w).
        policy_rejected_logps: Token log-probs of rejected response y_l under pi_theta, shape (B, T_l).
        chosen_mask: Binary mask for valid response tokens in y_w, shape (B, T_w).
        rejected_mask: Binary mask for valid response tokens in y_l, shape (B, T_l).
        ref_chosen_logps: Token log-probs under frozen pi_ref (required for "dpo" and "ipo").
        ref_rejected_logps: Token log-probs under frozen pi_ref (required for "dpo" and "ipo").
        method: "dpo" | "ipo" | "simpo" | "orpo".
        beta: Inverse temperature controlling KL/margin strength (typical: 0.1 for DPO, 2.0 for SimPO).
        simpo_gamma: Target reward margin gamma in SimPO (typical: 0.5 ~ 1.4).
        orpo_lambda: Weight on log-odds ratio term in ORPO (typical: 0.1 ~ 0.5).
        label_smoothing: Conservative DPO label smoothing c in [0, 0.5).
    """
    pi_w_sum, pi_w_mean = _masked_sum_and_mean(policy_chosen_logps, chosen_mask)
    pi_l_sum, pi_l_mean = _masked_sum_and_mean(policy_rejected_logps, rejected_mask)

    if method in ("dpo", "ipo"):
        if ref_chosen_logps is None or ref_rejected_logps is None:
            raise ValueError(f"method={method!r} requires ref_chosen_logps and ref_rejected_logps.")
        ref_w_sum, _ = _masked_sum_and_mean(ref_chosen_logps, chosen_mask)
        ref_l_sum, _ = _masked_sum_and_mean(ref_rejected_logps, rejected_mask)

        chosen_rewards = beta * (pi_w_sum - ref_w_sum)
        rejected_rewards = beta * (pi_l_sum - ref_l_sum)
        logits = chosen_rewards - rejected_rewards

        if method == "dpo":
            loss_vec = (
                -(1.0 - label_smoothing) * F.logsigmoid(logits)
                - label_smoothing * F.logsigmoid(-logits)
            )
        else:  # IPO: squared loss around target margin 1 / (2 * beta)
            raw_diff = (pi_w_sum - ref_w_sum) - (pi_l_sum - ref_l_sum)
            loss_vec = (raw_diff - 1.0 / (2.0 * beta)) ** 2

    elif method == "simpo":
        # Reference-free! Uses length-normalized log-likelihood as implicit reward.
        chosen_rewards = beta * pi_w_mean
        rejected_rewards = beta * pi_l_mean
        logits = (chosen_rewards - rejected_rewards) - simpo_gamma
        loss_vec = -F.logsigmoid(logits)

    elif method == "orpo":
        # Monolithic SFT + log-odds ratio penalty without a reference model.
        sft_nll = -pi_w_mean
        # log odds(y) = log(p / (1 - p)) = log_p - log(1 - exp(log_p)) = log_p - log(-expm1(log_p))
        eps = 1e-6
        pi_w_clamped = pi_w_mean.clamp(max=-eps)
        pi_l_clamped = pi_l_mean.clamp(max=-eps)
        log_odds_w = pi_w_clamped - torch.log(-torch.expm1(pi_w_clamped))
        log_odds_l = pi_l_clamped - torch.log(-torch.expm1(pi_l_clamped))
        chosen_rewards = log_odds_w
        rejected_rewards = log_odds_l
        loss_vec = sft_nll - orpo_lambda * F.logsigmoid(log_odds_w - log_odds_l)
    else:
        raise ValueError(f"Unsupported preference method: {method!r}")

    loss = loss_vec.mean()
    with torch.no_grad():
        margins = chosen_rewards - rejected_rewards
        acc = (margins > 0).float().mean().item()
        metrics = {
            f"{method}/loss": loss.item(),
            "rewards/chosen": chosen_rewards.mean().item(),
            "rewards/rejected": rejected_rewards.mean().item(),
            "rewards/margins": margins.mean().item(),
            "rewards/accuracies": acc,
            # Track raw sequence logps to diagnose "Likelihood Displacement" (both dropping!)
            "logps/chosen_mean": pi_w_mean.mean().item(),
            "logps/rejected_mean": pi_l_mean.mean().item(),
        }
    return loss, metrics
