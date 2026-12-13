#!/usr/bin/env bash
# ==============================================================================
# Route 05: On-Policy Distillation (OPD & OPD+RLVR Hybrid)
#           Student rolls out on-policy -> Frozen Teacher scores dense token KL!
# Usage:
#   bash tracks/05_on_policy_distillation/run.sh [opd|opd_rlvr] [--dry-run|--smoke|--launch]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

VARIANT="${1:-opd}"          # opd | opd_rlvr
ACTION="${2:---dry-run}"     # --dry-run | --smoke | --launch

STUDENT="${STUDENT:-Qwen/Qwen3-1.7B-Base}"
TEACHER="${TEACHER:-Qwen/Qwen3-32B}"
GROUP_SIZE="${GROUP_SIZE:-4}"
MAX_LEN="${MAX_LEN:-8192}"
LR="${LR:-2e-6}"
STEPS="${STEPS:-200}"
OPD_WEIGHT="${OPD_WEIGHT:-1.0}"
RLVR_WEIGHT="${RLVR_WEIGHT:-0.5}"

case "${VARIANT}" in
  opd|opd_rlvr) ;;
  *)
    echo "[Error] Unsupported variant '${VARIANT}'. Choose from: opd | opd_rlvr" >&2
    exit 1
    ;;
esac

echo "======================================================================"
echo " [Route 05 | On-Policy Distillation (OPD)]"
echo " Variant       : ${VARIANT}"
echo " Student Model : ${STUDENT} (On-policy Rollout + Learner)"
echo " Teacher Model : ${TEACHER} (Frozen Dense Token Logprob Scorer)"
echo " Hyperparams   : lr=${LR}, G=${GROUP_SIZE}, max_len=${MAX_LEN}, steps=${STEPS}"
if [[ "${VARIANT}" == "opd_rlvr" ]]; then
  echo " Hybrid Weights: opd_weight=${OPD_WEIGHT}, rlvr_weight=${RLVR_WEIGHT}"
fi
echo "======================================================================"

if [[ "${ACTION}" == "--smoke" ]]; then
  python3 - <<'PY'
import sys
try:
    import torch
except ImportError:
    print("[Smoke] PyTorch not installed in current env; install `pip install -e '.[train]'` on GPU node.")
    sys.exit(0)

from posttrain_compass.losses import (
    RLObjectiveConfig,
    compute_advantages,
    compute_opd_advantages,
    compute_policy_gradient_loss,
)

torch.manual_seed(11)
mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]])
old_student = -1.2 - torch.rand(4, 4)
teacher = -0.5 - 0.5 * torch.rand(4, 4)
log_pi = (old_student + 0.05 * torch.randn(4, 4)).detach().requires_grad_(True)

# Pure OPD dense token advantage
adv_opd = compute_opd_advantages(old_student, teacher, mask)
loss_opd, _ = compute_policy_gradient_loss(
    log_pi, old_student, adv_opd, mask, RLObjectiveConfig.from_preset("opd")
)
loss_opd.backward()

# Hybrid OPD + RLVR advantage
seq_r = torch.tensor([1.0, 0.0, 1.0, 0.0])
adv_rlvr = compute_advantages("grpo", response_mask=mask, seq_rewards=seq_r, group_size=4)
adv_hybrid = compute_opd_advantages(
    old_student, teacher, mask, outcome_advantages=adv_rlvr, opd_weight=1.0, rlvr_weight=0.5
)
print(f"[Smoke OK | Pure OPD  ] loss={loss_opd.item():+.4f} | grad_norm={log_pi.grad.norm().item():.4f}")
print(f"[Smoke OK | Hybrid Adv] sample_row_0={adv_hybrid[0].tolist()}")
PY
  exit 0
fi

if [[ "${ACTION}" == "--dry-run" ]]; then
  cat <<EOF
[Dry-Run | 8xH100 Disaggregated On-Policy Distillation (${VARIANT})]
  # GPUs 0-1: Student FSDP2 Learner (${STUDENT})
  # GPUs 2-3: Student vLLM Rollout Engine
  # GPUs 4-7: Frozen Teacher Logprob Scorer (${TEACHER}, TP=4)
  python3 -m posttrain_compass.engine.minimal_fsdp_vllm_loop \\
    --model ${STUDENT} \\
    --teacher-model ${TEACHER} \\
    --algo opd \\
    --group-size ${GROUP_SIZE} \\
    --max-response-len ${MAX_LEN} \\
    --lr ${LR} \\
    --steps ${STEPS}
EOF
  exit 0
fi

if [[ "${ACTION}" == "--launch" ]]; then
  exec python3 -m posttrain_compass.engine.minimal_fsdp_vllm_loop \
    --model "${STUDENT}" \
    --teacher-model "${TEACHER}" \
    --algo opd \
    --group-size "${GROUP_SIZE}" \
    --max-response-len "${MAX_LEN}" \
    --lr "${LR}" \
    --steps "${STEPS}"
fi

echo "[Error] Unknown action '${ACTION}'. Use --dry-run, --smoke, or --launch." >&2
exit 1
