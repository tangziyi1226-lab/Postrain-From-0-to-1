#!/usr/bin/env bash
# ==============================================================================
# Route 02: Offline & Online Preference Alignment (DPO / IPO / SimPO / ORPO)
# Usage:
#   bash tracks/02_preference_alignment/run.sh [dpo|ipo|simpo|orpo|online_dpo] [--dry-run|--smoke|--launch]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

METHOD="${1:-dpo}"           # dpo | ipo | simpo | orpo | online_dpo
ACTION="${2:---dry-run}"     # --dry-run | --smoke | --launch

MODEL="${MODEL:-checkpoints/01_sft_Qwen3-8B-Base}"
DATASET="${DATASET:-argilla/ultrafeedback-binarized-preferences-cleaned}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
LR="${LR:-5e-7}"

# Method-appropriate defaults (SimPO uses length-normalized beta ~2.0, DPO uses ~0.1)
if [[ "${METHOD}" == "simpo" ]]; then
  BETA="${BETA:-2.0}"
  SIMPO_GAMMA="${SIMPO_GAMMA:-0.5}"
  NEED_REF="false (1x Model Memory)"
elif [[ "${METHOD}" == "orpo" ]]; then
  BETA="${BETA:-0.1}"
  ORPO_LAMBDA="${ORPO_LAMBDA:-0.2}"
  NEED_REF="false (Monolithic SFT + Odds Ratio)"
else
  BETA="${BETA:-0.1}"
  NEED_REF="true (Frozen Reference Policy pi_ref)"
fi

case "${METHOD}" in
  dpo|ipo|simpo|orpo|online_dpo) ;;
  *)
    echo "[Error] Unsupported method '${METHOD}'. Choose from: dpo | ipo | simpo | orpo | online_dpo" >&2
    exit 1
    ;;
esac

echo "======================================================================"
echo " [Route 02 | Preference Alignment]"
echo " Method        : ${METHOD}"
echo " Init Model    : ${MODEL}"
echo " Dataset       : ${DATASET}"
echo " Reference Mdl : ${NEED_REF}"
echo " Hyperparams   : lr=${LR}, beta=${BETA}"
echo " Diagnostics   : rewards/margins, logps/chosen_mean, logps/rejected_mean"
echo "======================================================================"

if [[ "${ACTION}" == "--smoke" ]]; then
  python3 - <<'PY'
import sys
try:
    import torch
except ImportError:
    print("[Smoke] PyTorch not installed in current env; install `pip install -e '.[train]'` on GPU node.")
    sys.exit(0)

from posttrain_compass.losses.preference import compute_preference_loss

torch.manual_seed(0)
pi_w = torch.tensor([[-0.45, -0.35, -0.50], [-0.30, -0.25, 0.0]], requires_grad=True)
pi_l = torch.tensor([[-1.10, -1.40, -0.95], [-0.85, -1.05, 0.0]], requires_grad=True)
mask_w = torch.tensor([[1, 1, 1], [1, 1, 0]])
mask_l = torch.tensor([[1, 1, 1], [1, 1, 0]])
ref_w = pi_w.detach() - 0.08
ref_l = pi_l.detach() + 0.08

for m in ("dpo", "ipo", "simpo", "orpo"):
    beta = 2.0 if m == "simpo" else 0.1
    loss, metrics = compute_preference_loss(
        pi_w, pi_l, mask_w, mask_l, ref_w, ref_l, method=m, beta=beta
    )
    print(
        f"[Smoke OK | {m.upper():5s}] loss={loss.item():.4f} | "
        f"margin={metrics['rewards/margins']:.4f} | "
        f"chosen_logp={metrics['logps/chosen_mean']:.4f}"
    )
PY
  exit 0
fi

if [[ "${ACTION}" == "--dry-run" ]]; then
  if [[ "${METHOD}" == "online_dpo" ]]; then
    cat <<EOF
[Dry-Run | Online Iterative DPO (3 Rounds on 8xH100)]
  for round in 1 2 3; do
    # 1) Rollout 4 responses/prompt from current policy via vLLM (GPUs 4-7)
    # 2) Score with Verifier / Bradley-Terry RM -> form on-policy (y_w, y_l) pairs
    # 3) Run 1 epoch DPO update with beta=${BETA}, lr=${LR} (GPUs 0-3)
  done
EOF
  else
    UPPER_METHOD="$(printf '%s' "${METHOD}" | tr '[:lower:]' '[:upper:]')"
    cat <<EOF
[Dry-Run | Offline ${UPPER_METHOD} Launch Plan (${NPROC_PER_NODE}xGPU FSDP)]
  torchrun --nproc_per_node=${NPROC_PER_NODE} -m trl.commands.cli dpo \\
    --model_name_or_path ${MODEL} \\
    --dataset_name ${DATASET} \\
    --loss_type ${METHOD} \\
    --beta ${BETA} \\
    --learning_rate ${LR} \\
    --bf16 true \\
    --output_dir checkpoints/02_${METHOD}_$(basename "${MODEL}")
EOF
  fi
  exit 0
fi

if [[ "${ACTION}" == "--launch" ]]; then
  LOSS_ARG="${METHOD}"
  [[ "${METHOD}" == "online_dpo" || "${METHOD}" == "dpo" ]] && LOSS_ARG="sigmoid"
  exec torchrun --nproc_per_node="${NPROC_PER_NODE}" -m trl.commands.cli dpo \
    --model_name_or_path "${MODEL}" \
    --dataset_name "${DATASET}" \
    --loss_type "${LOSS_ARG}" \
    --beta "${BETA}" \
    --learning_rate "${LR}" \
    --bf16 true \
    --output_dir "checkpoints/02_${METHOD}_$(basename "${MODEL}")"
fi

echo "[Error] Unknown action '${ACTION}'. Use --dry-run, --smoke, or --launch." >&2
exit 1
