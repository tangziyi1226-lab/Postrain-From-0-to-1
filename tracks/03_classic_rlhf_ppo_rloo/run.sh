#!/usr/bin/env bash
# ==============================================================================
# Route 03: Classic RLHF & Critic-Free Variance-Reduced Baselines
#           (PPO with GAE / RLOO / REINFORCE++)
# Usage:
#   bash tracks/03_classic_rlhf_ppo_rloo/run.sh [ppo|rloo|reinforce_pp] [--dry-run|--smoke|--launch]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

ALGO="${1:-rloo}"            # ppo | rloo | reinforce_pp
ACTION="${2:---dry-run}"     # --dry-run | --smoke | --launch

MODEL="${MODEL:-Qwen/Qwen3-8B-Base}"
CRITIC_MODEL="${CRITIC_MODEL:-Qwen/Qwen3-8B-Base}"
DATASET="${DATASET:-data/math_rlhf_train.parquet}"
GROUP_SIZE="${GROUP_SIZE:-4}"
MAX_LEN="${MAX_LEN:-4096}"
LR="${LR:-1e-6}"
CRITIC_LR="${CRITIC_LR:-5e-6}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

case "${ALGO}" in
  ppo|rloo|reinforce_pp) ;;
  *)
    echo "[Error] Unsupported algo '${ALGO}'. Choose from: ppo | rloo | reinforce_pp" >&2
    exit 1
    ;;
esac

echo "======================================================================"
echo " [Route 03 | Classic RLHF & Variance-Reduced Policy Gradient]"
echo " Algorithm     : ${ALGO}"
echo " Actor Model   : ${MODEL}"
if [[ "${ALGO}" == "ppo" ]]; then
  echo " Critic Model  : ${CRITIC_MODEL} (critic_lr=${CRITIC_LR}, GAE gamma=1.0, lambda=0.95)"
else
  echo " Critic Model  : None (Critic-free baseline -> ~40% HBM saved!)"
fi
echo " Hyperparams   : actor_lr=${LR}, group_size=${GROUP_SIZE}, max_len=${MAX_LEN}"
echo "======================================================================"

if [[ "${ACTION}" == "--smoke" ]]; then
  python3 - <<'PY'
import sys
try:
    import torch
except ImportError:
    print("[Smoke] PyTorch not installed in current env; install `pip install -e '.[train]'` on GPU node.")
    sys.exit(0)

from posttrain_compass.losses import RLObjectiveConfig, compute_advantages, compute_policy_gradient_loss

torch.manual_seed(7)
mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
log_old = -torch.rand(4, 4)
log_pi = (log_old + 0.03 * torch.randn(4, 4)).detach().requires_grad_(True)

# 1) PPO-GAE
tok_r = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
vals = torch.tensor([[0.2, 0.4, 0.6, 0.0], [0.3, 0.2, 0.1, 0.1], [0.4, 0.7, 0.0, 0.0], [0.2, 0.2, 0.1, 0.0]])
adv_gae = compute_advantages("gae", response_mask=mask, token_rewards=tok_r, values=vals)
loss_ppo, _ = compute_policy_gradient_loss(log_pi, log_old, adv_gae, mask, RLObjectiveConfig.from_preset("ppo"))

# 2) RLOO
seq_r = torch.tensor([1.0, 0.0, 1.0, 0.0])
adv_rloo = compute_advantages("rloo", response_mask=mask, seq_rewards=seq_r, group_size=4)
loss_rloo, _ = compute_policy_gradient_loss(log_pi, log_old, adv_rloo, mask, RLObjectiveConfig.from_preset("rloo"), log_ref=log_old)

# 3) REINFORCE++
adv_rpp = compute_advantages("reinforce_pp", response_mask=mask, token_rewards=tok_r)
loss_rpp, _ = compute_policy_gradient_loss(log_pi, log_old, adv_rpp, mask, RLObjectiveConfig.from_preset("reinforce_pp"))

print(f"[Smoke OK | PPO-GAE    ] loss={loss_ppo.item():.4f} | adv[0]={adv_gae[0].tolist()}")
print(f"[Smoke OK | RLOO       ] loss={loss_rloo.item():.4f} | adv[0]={adv_rloo[0].tolist()}")
print(f"[Smoke OK | REINFORCE++] loss={loss_rpp.item():.4f} | adv[0]={adv_rpp[0].tolist()}")
PY
  exit 0
fi

if [[ "${ACTION}" == "--dry-run" ]]; then
  cat <<EOF
[Dry-Run | 8xH100 Distributed Launch Command (${ALGO})]
  python3 -m verl.trainer.main_ppo \\
    algorithm.adv_estimator=${ALGO/ppo/gae} \\
    actor_rollout_ref.model.path=${MODEL} \\
    actor_rollout_ref.actor.optim.lr=${LR} \\
    actor_rollout_ref.rollout.name=vllm \\
    actor_rollout_ref.rollout.n=${GROUP_SIZE} \\
    data.train_files=${DATASET} \\
    data.max_response_length=${MAX_LEN} \\
    trainer.n_gpus_per_node=${NPROC_PER_NODE} \\
    trainer.nnodes=1
EOF
  exit 0
fi

if [[ "${ACTION}" == "--launch" ]]; then
  ADV_EST="${ALGO}"
  [[ "${ALGO}" == "ppo" ]] && ADV_EST="gae"
  exec python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator="${ADV_EST}" \
    actor_rollout_ref.model.path="${MODEL}" \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="${GROUP_SIZE}" \
    data.train_files="${DATASET}" \
    data.max_response_length="${MAX_LEN}" \
    trainer.n_gpus_per_node="${NPROC_PER_NODE}" \
    trainer.nnodes=1
fi

echo "[Error] Unknown action '${ACTION}'. Use --dry-run, --smoke, or --launch." >&2
exit 1
