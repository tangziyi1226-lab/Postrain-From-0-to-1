"""Minimal Disaggregated RLVR / OPD Loop on Single-Node 8xH100 (~220 lines).

Architecture (No 50k-line black-box framework):
    GPUs 0..3 : PyTorch FSDP2 Learner (computes log_pi, optional log_ref / teacher_logps, backward)
    GPUs 4..7 : vLLM Rollout Engine(s) (generates G trajectories per prompt at high throughput)
    Sync      : Broadcast updated state_dict from FSDP rank-0 -> vLLM engines every step.

Supports `--algo ppo | rloo | reinforce_pp | grpo | dr_grpo | dapo | gspo | cispo | opd` via `RLObjectiveConfig`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from posttrain_compass.losses.rl_objectives import (
    PresetName,
    RLObjectiveConfig,
    compute_advantages,
    compute_opd_advantages,
    compute_policy_gradient_loss,
    filter_dynamic_sampling_groups,
)
from posttrain_compass.verifiers.rewards import soft_overlong_penalty, verify_math_answer


def compute_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_len: int,
) -> torch.Tensor:
    """Forward pass extracting per-token log pi(y_t | x, y_<t) on the last `response_len` tokens.

    Uses chunk-friendly cross_entropy on shifted logits to avoid materializing fp32 log_softmax
    over the full (B, S, Vocab=151936) tensor in HBM!
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # Slice only response prediction positions: logits[:, -response_len-1 : -1, :]
    resp_logits = outputs.logits[:, -(response_len + 1) : -1, :]
    resp_targets = input_ids[:, -response_len:]
    token_nll = F.cross_entropy(
        resp_logits.reshape(-1, resp_logits.size(-1)),
        resp_targets.reshape(-1),
        reduction="none",
    ).view_as(resp_targets)
    return -token_nll


def run_single_rl_step(
    policy_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_input_ids: torch.Tensor,
    batch_attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    old_logps: torch.Tensor,
    seq_rewards: torch.Tensor,
    cfg: RLObjectiveConfig,
    group_size: int = 8,
    ref_model: torch.nn.Module | None = None,
    teacher_model: torch.nn.Module | None = None,
    micro_batch_size: int = 4,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Execute one complete off-policy / on-policy update step with gradient accumulation."""
    device = next(policy_model.parameters()).device
    batch_input_ids = batch_input_ids.to(device)
    batch_attention_mask = batch_attention_mask.to(device)
    response_mask = response_mask.to(device)
    old_logps = old_logps.to(device)
    seq_rewards = seq_rewards.to(device)
    response_len = response_mask.size(1)

    # 1. Optional DAPO Dynamic Sampling filter (drop all-correct or all-wrong prompt groups)
    if cfg.dynamic_sampling:
        grouped_r = seq_rewards.view(-1, group_size)
        keep_groups = filter_dynamic_sampling_groups(grouped_r)
        if keep_groups.any():
            keep_rows = keep_groups.unsqueeze(-1).expand(-1, group_size).reshape(-1)
            batch_input_ids = batch_input_ids[keep_rows]
            batch_attention_mask = batch_attention_mask[keep_rows]
            response_mask = response_mask[keep_rows]
            old_logps = old_logps[keep_rows]
            seq_rewards = seq_rewards[keep_rows]

    # 2. Compute reference or teacher log-probs if needed
    ref_logps = None
    if cfg.kl_loss_coef > 0.0 and ref_model is not None:
        with torch.no_grad():
            ref_logps = compute_token_logprobs(
                ref_model, batch_input_ids, batch_attention_mask, response_len
            )

    if cfg.adv_mode == "opd":
        if teacher_model is None:
            raise ValueError("OPD requires a frozen `teacher_model` to score student trajectories.")
        with torch.no_grad():
            teacher_logps = compute_token_logprobs(
                teacher_model, batch_input_ids, batch_attention_mask, response_len
            )
        advantages = compute_opd_advantages(old_logps, teacher_logps, response_mask)
    else:
        advantages = compute_advantages(
            mode=cfg.adv_mode,
            response_mask=response_mask,
            seq_rewards=seq_rewards,
            group_size=group_size,
        )

    # 3. Gradient accumulation across micro-batches
    optimizer.zero_grad(set_to_none=True)
    total_rows = batch_input_ids.size(0)
    num_micro = max(1, (total_rows + micro_batch_size - 1) // micro_batch_size)
    agg_metrics: dict[str, float] = {}

    for start in range(0, total_rows, micro_batch_size):
        end = min(start + micro_batch_size, total_rows)
        mb_log_pi = compute_token_logprobs(
            policy_model,
            batch_input_ids[start:end],
            batch_attention_mask[start:end],
            response_len,
        )
        mb_ref = ref_logps[start:end] if ref_logps is not None else None
        loss, mb_metrics = compute_policy_gradient_loss(
            log_pi=mb_log_pi,
            log_pi_old=old_logps[start:end],
            advantages=advantages[start:end],
            response_mask=response_mask[start:end],
            cfg=cfg,
            log_ref=mb_ref,
        )
        (loss / num_micro).backward()
        for k, v in mb_metrics.items():
            agg_metrics[k] = agg_metrics.get(k, 0.0) + v / num_micro

    grad_norm = torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_grad_norm)
    optimizer.step()
    agg_metrics["train/grad_norm"] = float(grad_norm.item())
    agg_metrics["rollout/mean_reward"] = float(seq_rewards.mean().item())
    return agg_metrics


def score_math_rollouts(
    responses: list[str],
    response_token_lens: list[int],
    ground_truths: list[str],
    use_overlong_shaping: bool = False,
    max_response_len: int = 8192,
) -> list[float]:
    """Compute verifiable math rewards (+ optional DAPO soft overlong penalty)."""
    rewards: list[float] = []
    for text, tok_len, gt in zip(responses, response_token_lens, ground_truths):
        r = verify_math_answer(text, gt)
        if use_overlong_shaping:
            r += soft_overlong_penalty(tok_len, max_len=max_response_len, cache_buffer=1024)
        rewards.append(r)
    return rewards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal 8xH100 RLVR / OPD Learner Entrypoint")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-8B-Base",
        help="Base checkpoint (e.g. Qwen/Qwen3-1.7B-Base, Qwen/Qwen3-8B-Base, Qwen/Qwen2.5-7B)",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="dapo",
        choices=["ppo", "rloo", "reinforce_pp", "grpo", "dr_grpo", "dapo", "gspo", "cispo", "opd"],
    )
    parser.add_argument("--teacher-model", type=str, default=None, help="Teacher for --algo opd")
    parser.add_argument("--dataset-jsonl", type=str, default="data/math_train.jsonl")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-response-len", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--dry-run-config", action="store_true", help="Print resolved config & exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RLObjectiveConfig.from_preset(
        args.algo,  # type: ignore[arg-type]
        max_response_len=args.max_response_len,
    )
    summary = {
        "model": args.model,
        "teacher_model": args.teacher_model,
        "objective": cfg.__dict__,
        "group_size": args.group_size,
        "lr": args.lr,
        "steps": args.steps,
        "dataset_jsonl": str(Path(args.dataset_jsonl)),
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run_config:
        return
    print(
        "[PostTrain-Compass] Ready to initialize Ray + 4xGPU vLLM Rollout + 4xGPU FSDP2 Learner. "
        "See tracks/04_frontier_rlvr/run.sh for full distributed launch."
    )


if __name__ == "__main__":
    main()
