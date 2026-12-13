#!/usr/bin/env bash
# ==============================================================================
# Route 04: Frontier RLVR Arena (GRPO / Dr.GRPO / DAPO / GSPO / CISPO)
#           Supports Single-Node 8xH100 Disaggregated & Multi-Node 32xA100 MoE
# Usage:
#   bash tracks/04_frontier_rlvr/run.sh [grpo|dr_grpo|dapo|gspo|cispo] [--dry-run|--smoke|--launch]
# Env Overrides:
#   CLUSTER=8xh100 (default) | 32xa100
#   MODEL=Qwen/Qwen3-8B-Base (or Qwen/Qwen3-30B-A3B-Base on 32xa100)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

ALGO="${1:-dapo}"            # grpo | dr_grpo | dapo | gspo | cispo
ACTION="${2:---dry-run}"     # --dry-run | --smoke | --launch
CLUSTER="${CLUSTER:-8xh100}" # 8xh100 | 32xa100

if [[ "${CLUSTER}" == "32xa100" ]]; then
  MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-Base}"
  MAX_LEN="${MAX_LEN:-16384}"
  GROUP_SIZE="${GROUP_SIZE:-16}"
  NNODES="${NNODES:-4}"
else
  MODEL="${MODEL:-Qwen/Qwen3-8B-Base}"
  MAX_LEN="${MAX_LEN:-8192}"
  GROUP_SIZE="${GROUP_SIZE:-8}"
  NNODES=1
fi
LR="${LR:-1e-6}"
STEPS="${STEPS:-400}"

case "${ALGO}" in
  grpo|dr_grpo|dapo|gspo|cispo) ;;
  *)
    echo "[Error] Unsupported RLVR algo '${ALGO}'. Choose from: grpo | dr_grpo | dapo | gspo | cispo" >&2
    exit 1
    ;;
esac

echo "======================================================================"
echo " [Route 04 | Frontier RLVR Arena]"
echo " Cluster      : ${CLUSTER} (nnodes=${NNODES})"
echo " Base Model   : ${MODEL}"
echo " Algorithm    : ${ALGO} | Group Size G=${GROUP_SIZE} | Max CoT=${MAX_LEN}"
echo " Learning Rate: ${LR} | Steps=${STEPS}"
echo "======================================================================"

if [[ "${ACTION}" == "--smoke" ]]; then
  python3 - <<'PY'
import sys
from posttrain_compass.verifiers.rewards import verify_countdown, verify_math_answer

assert verify_math_answer("<think>14/28=0.5</think><answer>\\boxed{\\frac{1}{2}}</answer>", "0.5") == 1.0
assert verify_countdown("<think>(25+3)*2=56</think><answer>(25 + 3) * 2</answer>", 56, [25, 3, 2]) == 1.0
print("[Smoke OK] Rule-based Math & Countdown verifiers passed.")

try:
    import torch
except ImportError:
    print("[Smoke] PyTorch not installed in current env; install `pip install -e '.[train]'` for tensor grad checks.")
    sys.exit(0)

from posttrain_compass.losses import RLObjectiveConfig, compute_advantages, compute_policy_gradient_loss

torch.manual_seed(42)
seq_r = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
mask = torch.tensor([[1,1,1,0],[1,1,1,1],[1,1,0,0],[1,1,1,1],[1,1,1,0],[1,1,0,0],[1,1,1,1],[1,0,0,0]])
log_old = -torch.rand(8, 4)
log_ref = log_old - 0.04

for name in ("grpo", "dr_grpo", "dapo", "gspo", "cispo"):
    cfg = RLObjectiveConfig.from_preset(name, max_response_len=16)
    adv = compute_advantages(cfg.adv_mode, response_mask=mask, seq_rewards=seq_r, group_size=4)
    log_pi = (log_old + 0.05 * torch.randn(8, 4)).detach().requires_grad_(True)
    loss, metrics = compute_policy_gradient_loss(log_pi, log_old, adv, mask, cfg, log_ref=log_ref)
    loss.backward()
    print(
        f"[Smoke OK | {name:7s}] loss={loss.item():+.4f} | "
        f"clip_frac={metrics[f'{name}/clip_frac']:.3f} | grad_norm={log_pi.grad.norm().item():.4f}"
    )
PY
  exit 0
fi

if [[ "${ACTION}" == "--dry-run" ]]; then
  if [[ "${CLUSTER}" == "32xa100" ]]; then
    CLIP_HIGH="0.28"
    [[ "${ALGO}" == "grpo" || "${ALGO}" == "dr_grpo" ]] && CLIP_HIGH="0.20"
    cat <<EOF
[Dry-Run | 32xA100 (4x8 GPUs) Ray + verl Multi-Node Launch Plan]
  # 1. Head Node:   ray start --head --port=6379 --num-gpus=8
  # 2. Workers 1-3: ray start --address="\${HEAD_IP}:6379" --num-gpus=8
  # 3. Submit Job (${ALGO} on ${MODEL}):
  python3 -m verl.trainer.main_ppo \\
    algorithm.adv_estimator=grpo \\
    actor_rollout_ref.model.path=${MODEL} \\
    actor_rollout_ref.actor.clip_ratio_low=0.20 \\
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_HIGH} \\
    actor_rollout_ref.actor.loss_agg_mode=token-mean \\
    actor_rollout_ref.rollout.name=vllm \\
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \\
    actor_rollout_ref.rollout.n=${GROUP_SIZE} \\
    data.max_prompt_length=2048 \\
    data.max_response_length=${MAX_LEN} \\
    trainer.nnodes=${NNODES} \\
    trainer.n_gpus_per_node=8
EOF
  else
    cat <<EOF
[Dry-Run | Single-Node 8xH100 Disaggregated RLVR Loop]
  # GPUs 0-3: PyTorch FSDP2 Learner | GPUs 4-7: vLLM Rollout Engines
  python3 -m posttrain_compass.engine.minimal_fsdp_vllm_loop \\
    --model ${MODEL} \\
    --algo ${ALGO} \\
    --group-size ${GROUP_SIZE} \\
    --max-response-len ${MAX_LEN} \\
    --lr ${LR} \\
    --steps ${STEPS}
EOF
  fi
  exit 0
fi

if [[ "${ACTION}" == "--launch" ]]; then
  if [[ "${CLUSTER}" == "32xa100" ]]; then
    CLIP_HIGH="0.28"
    [[ "${ALGO}" == "grpo" || "${ALGO}" == "dr_grpo" ]] && CLIP_HIGH="0.20"
    exec python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo \
      actor_rollout_ref.model.path="${MODEL}" \
      actor_rollout_ref.actor.clip_ratio_low=0.20 \
      actor_rollout_ref.actor.clip_ratio_high="${CLIP_HIGH}" \
      actor_rollout_ref.actor.loss_agg_mode=token-mean \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
      actor_rollout_ref.rollout.n="${GROUP_SIZE}" \
      data.max_prompt_length=2048 \
      data.max_response_length="${MAX_LEN}" \
      trainer.nnodes="${NNODES}" \
      trainer.n_gpus_per_node=8
  else
    exec python3 -m posttrain_compass.engine.minimal_fsdp_vllm_loop \
      --model "${MODEL}" \
      --algo "${ALGO}" \
      --group-size "${GROUP_SIZE}" \
      --max-response-len "${MAX_LEN}" \
      --lr "${LR}" \
      --steps "${STEPS}"
  fi
fi

echo "[Error] Unknown action '${ACTION}'. Use --dry-run, --smoke, or --launch." >&2
exit 1
