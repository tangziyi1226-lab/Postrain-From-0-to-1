"""Unified Policy Gradient & Frontier RLVR Objective Zoo (2024–2026).

Covers 9 core post-training RL / distillation methods under ONE clean mathematical decomposition:
    1. PPO          : GAE(gamma, lambda) with Critic + symmetric token clip + token_mean
    2. RLOO         : Leave-One-Out unbiased group baseline + symmetric clip + seq_mean
    3. REINFORCE++  : Token-level KL reward shaping + global batch advantage whitening
    4. GRPO         : Group z-score advantage + symmetric clip + seq_mean + k3 KL penalty
    5. Dr.GRPO      : Unscaled group-centered advantage (no std div) + constant max_len norm
                      (eliminates length bloat on wrong answers & question difficulty bias)
    6. DAPO         : Asymmetric Clip-Higher [1-eps_low, 1+eps_high] + token_mean norm
                      + Dynamic Sampling group filter + Soft Overlong reward shaping
    7. GSPO (Qwen)  : Sequence-level geometric-mean importance ratio clip (stabilizes long-CoT & MoE)
    8. CISPO(MiniMax): Detached clipped IS weight * log_pi (preserves gradients on clipped fork tokens!)
    9. OPD          : On-Policy Distillation using dense per-token (log pi_teacher - log pi_old) advantage
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .kl import KLEstimatorType, compute_approx_kl

AdvMode = Literal["gae", "rloo", "reinforce_pp", "grpo", "dr_grpo", "opd"]
RatioMode = Literal["token", "sequence_geomean"]
LossMode = Literal["ppo_clip", "cispo_detached_is"]
AggMode = Literal["seq_mean", "token_mean", "constant_max_len"]
PresetName = Literal[
    "ppo", "rloo", "reinforce_pp", "grpo", "dr_grpo", "dapo", "gspo", "cispo", "opd"
]


@dataclass
class RLObjectiveConfig:
    """Explicit decomposition of every design axis across modern RL post-training methods."""

    name: str = "grpo"
    adv_mode: AdvMode = "grpo"
    ratio_mode: RatioMode = "token"
    loss_mode: LossMode = "ppo_clip"
    agg_mode: AggMode = "seq_mean"
    eps_low: float = 0.20
    eps_high: float = 0.20
    kl_loss_coef: float = 0.04
    kl_estimator: KLEstimatorType = "k3"
    max_response_len: int = 4096
    dynamic_sampling: bool = False
    dual_clip_c: float | None = 3.0  # Prevents extreme negative ratio explosion when A < 0

    @classmethod
    def from_preset(cls, preset: PresetName, max_response_len: int = 4096) -> "RLObjectiveConfig":
        presets: dict[PresetName, RLObjectiveConfig] = {
            "ppo": cls(
                name="ppo",
                adv_mode="gae",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="token_mean",
                eps_low=0.20,
                eps_high=0.20,
                kl_loss_coef=0.0,  # PPO typically folds KL into token rewards before GAE
                max_response_len=max_response_len,
            ),
            "rloo": cls(
                name="rloo",
                adv_mode="rloo",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="seq_mean",
                eps_low=0.20,
                eps_high=0.20,
                kl_loss_coef=0.02,
                max_response_len=max_response_len,
            ),
            "reinforce_pp": cls(
                name="reinforce_pp",
                adv_mode="reinforce_pp",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="token_mean",
                eps_low=0.20,
                eps_high=0.20,
                kl_loss_coef=0.0,
                max_response_len=max_response_len,
            ),
            "grpo": cls(
                name="grpo",
                adv_mode="grpo",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="seq_mean",
                eps_low=0.20,
                eps_high=0.20,
                kl_loss_coef=0.04,
                kl_estimator="k3",
                max_response_len=max_response_len,
            ),
            "dr_grpo": cls(
                name="dr_grpo",
                adv_mode="dr_grpo",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="constant_max_len",
                eps_low=0.20,
                eps_high=0.20,
                kl_loss_coef=0.0,
                max_response_len=max_response_len,
            ),
            "dapo": cls(
                name="dapo",
                adv_mode="grpo",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="token_mean",
                eps_low=0.20,
                eps_high=0.28,  # Decoupled Clip-Higher prevents entropy collapse!
                kl_loss_coef=0.0,
                dynamic_sampling=True,
                max_response_len=max_response_len,
            ),
            "gspo": cls(
                name="gspo",
                adv_mode="grpo",
                ratio_mode="sequence_geomean",
                loss_mode="ppo_clip",
                agg_mode="seq_mean",
                # Sequence geometric-mean ratio moves on per-token log-avg scale (~3e-4 to 4e-4)
                eps_low=3e-4,
                eps_high=4e-4,
                kl_loss_coef=0.0,
                max_response_len=max_response_len,
            ),
            "cispo": cls(
                name="cispo",
                adv_mode="grpo",
                ratio_mode="token",
                loss_mode="cispo_detached_is",
                agg_mode="token_mean",
                eps_low=0.20,
                eps_high=0.28,
                kl_loss_coef=0.0,
                max_response_len=max_response_len,
            ),
            "opd": cls(
                name="opd",
                adv_mode="opd",
                ratio_mode="token",
                loss_mode="ppo_clip",
                agg_mode="token_mean",
                eps_low=0.20,
                eps_high=0.20,
                kl_loss_coef=0.0,
                max_response_len=max_response_len,
            ),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset {preset!r}. Available: {list(presets)}")
        return presets[preset]


def filter_dynamic_sampling_groups(
    group_rewards: torch.Tensor, min_std: float = 1e-6
) -> torch.Tensor:
    """DAPO Dynamic Sampling: keep only prompt groups with non-zero reward variance.

    In outcome-reward RL, prompt groups where all G rollouts score 1.0 (too easy) or all score 0.0
    (currently unsolvable) produce zero group-relative advantage and waste gradient steps while
    shrinking effective batch size.

    Args:
        group_rewards: Tensor of shape (num_prompts, group_size).

    Returns:
        Boolean mask of shape (num_prompts,) indicating informative groups.
    """
    return group_rewards.std(dim=-1, unbiased=False) > min_std


def compute_opd_advantages(
    old_student_logps: torch.Tensor,
    teacher_logps: torch.Tensor,
    response_mask: torch.Tensor,
    outcome_advantages: torch.Tensor | None = None,
    opd_weight: float = 1.0,
    rlvr_weight: float = 0.0,
) -> torch.Tensor:
    """Compute On-Policy Distillation (OPD) dense per-token advantages.

    Minimizing token-level Reverse KL D_KL(pi_theta || pi_teacher) on student rollouts y ~ pi_old
    is equivalent to policy gradient with token advantage:
        A_t^OPD = log pi_teacher(y_t | x, y_<t) - log pi_old(y_t | x, y_<t).

    Optionally blends dense teacher supervision with sparse RLVR outcome advantages!
    """
    mask_f = response_mask.to(old_student_logps.dtype)
    opd_adv = (teacher_logps - old_student_logps) * mask_f
    if outcome_advantages is not None and rlvr_weight != 0.0:
        return (opd_weight * opd_adv + rlvr_weight * outcome_advantages) * mask_f
    return opd_weight * opd_adv


def compute_advantages(
    mode: AdvMode,
    response_mask: torch.Tensor,
    seq_rewards: torch.Tensor | None = None,
    group_size: int = 8,
    token_rewards: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-token advantages of shape (B, T) across PPO / RLOO / REINFORCE++ / GRPO / Dr.GRPO.

    Args:
        mode: Advantage estimator name.
        response_mask: Binary mask of valid response tokens, shape (B, T).
        seq_rewards: Sequence-level scalar rewards, shape (B,), required for group methods
                     (where B = num_prompts * group_size).
        group_size: Number of rollouts G sampled per prompt.
        token_rewards: Per-token shaped rewards, shape (B, T), required for "gae" & "reinforce_pp".
        values: Critic value predictions V(s_t), shape (B, T), required for "gae".
    """
    mask_f = response_mask.to(dtype=torch.float32)
    batch_size, seq_len = response_mask.shape

    if mode in ("grpo", "dr_grpo", "rloo"):
        if seq_rewards is None:
            raise ValueError(f"mode={mode!r} requires seq_rewards of shape (B,).")
        if batch_size % group_size != 0:
            raise ValueError(f"batch_size={batch_size} must be divisible by group_size={group_size}.")

        grouped = seq_rewards.float().view(-1, group_size)  # (P, G)
        mean_g = grouped.mean(dim=-1, keepdim=True)

        if mode == "grpo":
            std_g = grouped.std(dim=-1, unbiased=False, keepdim=True)
            adv_seq = (grouped - mean_g) / (std_g + eps)
        elif mode == "dr_grpo":
            # Dr.GRPO: NO division by std_g -> avoids overweighting near-0/near-1 variance prompts
            adv_seq = grouped - mean_g
        else:  # RLOO: exact unbiased leave-one-out baseline
            if group_size < 2:
                raise ValueError("RLOO requires group_size >= 2.")
            adv_seq = (group_size / (group_size - 1.0)) * (grouped - mean_g)

        return adv_seq.reshape(batch_size, 1) * mask_f

    if mode == "reinforce_pp":
        if token_rewards is None:
            raise ValueError("mode='reinforce_pp' requires token_rewards of shape (B, T).")
        returns = torch.zeros_like(token_rewards, dtype=torch.float32)
        running = torch.zeros(batch_size, device=token_rewards.device, dtype=torch.float32)
        for t in range(seq_len - 1, -1, -1):
            m_t = mask_f[:, t]
            running = m_t * (token_rewards[:, t].float() + gamma * running) + (1.0 - m_t) * running
            returns[:, t] = running * m_t

        valid = response_mask.bool()
        if valid.sum() > 1:
            v_vals = returns[valid]
            returns = (returns - v_vals.mean()) / (v_vals.std(unbiased=False) + eps)
        return returns * mask_f

    if mode == "gae":
        if token_rewards is None or values is None:
            raise ValueError("mode='gae' requires both token_rewards and Critic values of shape (B, T).")
        advantages = torch.zeros_like(token_rewards, dtype=torch.float32)
        last_gae = torch.zeros(batch_size, device=token_rewards.device, dtype=torch.float32)
        next_val = torch.zeros(batch_size, device=token_rewards.device, dtype=torch.float32)

        for t in range(seq_len - 1, -1, -1):
            m_t = mask_f[:, t]
            delta = token_rewards[:, t].float() + gamma * next_val - values[:, t].float()
            new_gae = delta + gamma * gae_lambda * last_gae
            # Preserve state across right-padding tokens; update only on valid response tokens
            last_gae = m_t * new_gae + (1.0 - m_t) * last_gae
            next_val = m_t * values[:, t].float() + (1.0 - m_t) * next_val
            advantages[:, t] = last_gae * m_t

        valid = response_mask.bool()
        if valid.sum() > 1:
            v_adv = advantages[valid]
            advantages = (advantages - v_adv.mean()) / (v_adv.std(unbiased=False) + eps)
        return advantages * mask_f

    raise ValueError(f"Unsupported advantage mode: {mode!r} (for 'opd', call compute_opd_advantages).")


def _aggregate_token_loss(
    per_token_loss: torch.Tensor,
    response_mask: torch.Tensor,
    agg_mode: AggMode,
    max_response_len: int,
) -> torch.Tensor:
    mask_f = response_mask.to(per_token_loss.dtype)
    masked = per_token_loss * mask_f

    if agg_mode == "token_mean":
        # DAPO / PPO / CISPO: every generated token across the batch contributes equally
        return masked.sum() / mask_f.sum().clamp(min=1.0)
    if agg_mode == "seq_mean":
        # Original GRPO / RLOO: average inside each sequence first, then average over sequences
        seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)
        return (masked.sum(dim=-1) / seq_lens).mean()
    if agg_mode == "constant_max_len":
        # Dr.GRPO: divide by constant L_max so wrong answers cannot dilute penalty by rambling!
        return (masked.sum(dim=-1) / float(max_response_len)).mean()

    raise ValueError(f"Unknown agg_mode: {agg_mode!r}")


def compute_policy_gradient_loss(
    log_pi: torch.Tensor,
    log_pi_old: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cfg: RLObjectiveConfig,
    log_ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute policy gradient loss + optional KL loss across all 9 RL/OPD configurations.

    Args:
        log_pi: Current policy token log-probabilities, shape (B, T), requires_grad=True.
        log_pi_old: Rollout behavior policy token log-probabilities, shape (B, T), detached.
        advantages: Per-token (or sequence-broadcast) advantages, shape (B, T).
        response_mask: Binary mask of valid response tokens, shape (B, T).
        cfg: `RLObjectiveConfig` specifying ratio_mode, loss_mode, clipping bounds, and aggregation.
        log_ref: Reference policy log-probs, shape (B, T), needed only if `cfg.kl_loss_coef > 0`.
    """
    mask_f = response_mask.to(log_pi.dtype)
    adv = advantages.detach().to(log_pi.dtype)
    log_ratio = (log_pi - log_pi_old.detach()) * mask_f

    low_bound = 1.0 - cfg.eps_low
    high_bound = 1.0 + cfg.eps_high

    if cfg.ratio_mode == "sequence_geomean":
        # GSPO (Qwen): sequence-level geometric-mean importance ratio
        # s_i(theta) = exp( (1 / |y_i|) * sum_t log(pi_theta / pi_old) )
        seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)
        seq_log_ratio = (log_ratio.sum(dim=-1) / seq_lens).clamp(min=-10.0, max=10.0)
        seq_ratio = torch.exp(seq_log_ratio)  # (B,)
        seq_adv = (adv * mask_f).sum(dim=-1) / seq_lens  # (B,)

        clipped_seq_ratio = torch.clamp(seq_ratio, min=low_bound, max=high_bound)
        surr1 = seq_ratio * seq_adv
        surr2 = clipped_seq_ratio * seq_adv
        pg_loss = -torch.minimum(surr1, surr2).mean()

        clip_frac = ((seq_ratio < low_bound) | (seq_ratio > high_bound)).float().mean().item()
        mean_ratio = seq_ratio.detach().mean().item()

    elif cfg.ratio_mode == "token":
        ratio = torch.exp(log_ratio.clamp(min=-20.0, max=20.0))
        clipped_ratio = torch.clamp(ratio, min=low_bound, max=high_bound)

        if cfg.loss_mode == "cispo_detached_is":
            # CISPO (MiniMax-M1): stop-gradient clipped IS weight * log_pi
            # Crucially preserves non-zero gradient on clipped reflective/fork tokens!
            per_token_loss = -(clipped_ratio.detach() * adv * log_pi)
        elif cfg.loss_mode == "ppo_clip":
            surr1 = ratio * adv
            surr2 = clipped_ratio * adv
            pg_min = torch.minimum(surr1, surr2)
            if cfg.dual_clip_c is not None:
                # Dual-clip PPO prevents unbounded negative updates when A < 0 and ratio >> 1
                dual = cfg.dual_clip_c * adv
                pg_obj = torch.where(adv < 0, torch.maximum(pg_min, dual), pg_min)
            else:
                pg_obj = pg_min
            per_token_loss = -pg_obj
        else:
            raise ValueError(f"Unsupported loss_mode: {cfg.loss_mode!r}")

        pg_loss = _aggregate_token_loss(
            per_token_loss, response_mask, cfg.agg_mode, cfg.max_response_len
        )
        with torch.no_grad():
            is_clipped = ((ratio < low_bound) | (ratio > high_bound)) & response_mask.bool()
            clip_frac = (is_clipped.float().sum() / mask_f.sum().clamp(min=1.0)).item()
            mean_ratio = ((ratio * mask_f).sum() / mask_f.sum().clamp(min=1.0)).item()
    else:
        raise ValueError(f"Unsupported ratio_mode: {cfg.ratio_mode!r}")

    kl_val = 0.0
    total_loss = pg_loss
    if cfg.kl_loss_coef > 0.0:
        if log_ref is None:
            raise ValueError("cfg.kl_loss_coef > 0 requires log_ref.")
        token_kl = compute_approx_kl(log_pi, log_ref.detach(), estimator=cfg.kl_estimator)
        kl_loss = _aggregate_token_loss(token_kl, response_mask, cfg.agg_mode, cfg.max_response_len)
        total_loss = pg_loss + cfg.kl_loss_coef * kl_loss
        kl_val = kl_loss.detach().item()

    with torch.no_grad():
        approx_entropy = (-(log_pi * mask_f).sum() / mask_f.sum().clamp(min=1.0)).item()
        avg_resp_len = mask_f.sum(dim=-1).mean().item()
        metrics = {
            f"{cfg.name}/total_loss": total_loss.item(),
            f"{cfg.name}/pg_loss": pg_loss.item(),
            f"{cfg.name}/kl_loss": kl_val,
            "rollout/clip_fraction": clip_frac,
            "rollout/mean_is_ratio": mean_ratio,
            "rollout/approx_token_entropy": approx_entropy,
            "rollout/mean_response_len": avg_resp_len,
        }
    return total_loss, metrics
