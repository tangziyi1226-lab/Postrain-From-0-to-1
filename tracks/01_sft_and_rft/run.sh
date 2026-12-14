#!/usr/bin/env bash
# ==============================================================================
# Route 01: Supervised Fine-Tuning (Varlen Sequence Packing) & Best-of-N RFT
# Usage:
#   bash tracks/01_sft_and_rft/run.sh [sft|rft|cot_distill] [--dry-run|--smoke|--live|--launch]
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${PYTHONPATH:-}"

METHOD="${1:-sft}"           # sft | rft | cot_distill
ACTION="${2:---dry-run}"     # --dry-run | --smoke | --launch

MODEL="${MODEL:-Qwen/Qwen3-8B-Base}"
DATASET="${DATASET:-open-thoughts/OpenThoughts-114k}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-16384}"
LR="${LR:-1e-5}"
EPOCHS="${EPOCHS:-3}"
RFT_N="${RFT_N:-8}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/checkpoints/01_${METHOD}_$(basename "${MODEL}")}"

case "${METHOD}" in
  sft|rft|cot_distill) ;;
  *)
    echo "[Error] Unsupported method '${METHOD}'. Choose from: sft | rft | cot_distill" >&2
    exit 1
    ;;
esac

echo "======================================================================"
echo " [Route 01 | SFT & RFT]"
echo " Method       : ${METHOD}"
echo " Base Model   : ${MODEL}"
echo " Dataset      : ${DATASET}"
echo " Max Seq Len  : ${MAX_SEQ_LEN} (FlashAttention Varlen Packing)"
echo " Learning Rate: ${LR} | Epochs: ${EPOCHS}"
echo " Output Dir   : ${OUTPUT_DIR}"
echo "======================================================================"

if [[ "${ACTION}" == "--smoke" ]]; then
  python3 - <<'PY'
import sys
try:
    import torch
except ImportError:
    print("[Smoke] PyTorch not installed in current env; install `pip install -e '.[train]'` on GPU node.")
    sys.exit(0)

from posttrain_compass.losses.sft import build_packed_position_ids, compute_sft_loss

torch.manual_seed(42)
logits = torch.randn(2, 8, 64, requires_grad=True)
labels = torch.tensor([
    [-100, -100, 11, 23, 7, 9, -100, -100],
    [-100, 5, 19, 31, 4, 8, 2, -100],
])
loss_tok, metrics_tok = compute_sft_loss(logits, labels, reduction="token_mean")
loss_tok.backward()
packed_pos = build_packed_position_ids([0, 4, 7, 12])
print("[Smoke OK] compute_sft_loss metrics:", metrics_tok)
print("[Smoke OK] grad norm:", float(logits.grad.norm().item()))
print("[Smoke OK] packed reset position_ids:", packed_pos.tolist())
PY
  exit 0
fi

if [[ "${ACTION}" == "--dry-run" ]]; then
  if [[ "${METHOD}" == "rft" ]]; then
    cat <<EOF
[Dry-Run | Step 1: Best-of-${RFT_N} Rollout & Verifier Filtering]
  python3 eval/run_eval.py \\
    --rollout-jsonl eval/sample_rollouts.jsonl \\
    --task math \\
    --benchmark-name GSM8K-Train-Filter \\
    --no-write-leaderboard

[Dry-Run | Step 2: 8xGPU FSDP2 SFT on Verified Trajectories]
EOF
  fi
  cat <<EOF
  torchrun --nproc_per_node=${NPROC_PER_NODE} -m verl.trainer.fsdp_sft_trainer \\
    data.train_files=data/${METHOD}_train.parquet \\
    model.partial_pretrain=${MODEL} \\
    data.max_length=${MAX_SEQ_LEN} \\
    optim.lr=${LR} \\
    trainer.total_epochs=${EPOCHS} \\
    ulysses_sequence_parallel_size=2 \\
    trainer.default_local_dir=${OUTPUT_DIR}
EOF
  exit 0
fi

if [[ "${ACTION}" == "--live" ]]; then
  DATA_FILE="${REPO_ROOT}/data/sft_math_1500.jsonl"
  if [[ ! -f "${DATA_FILE}" ]]; then
    python3 "${REPO_ROOT}/tracks/01_sft_and_rft/prepare_sft_data.py" --out "${DATA_FILE}"
  fi
  LIVE_MODEL="${MODEL}"
  if [[ -d "/scratch/${USER}/models/$(basename "${MODEL}")" ]]; then
    LIVE_MODEL="/scratch/${USER}/models/$(basename "${MODEL}")"
  fi
  exec python3 "${REPO_ROOT}/tracks/01_sft_and_rft/train_sft_live.py" \
    --model "${LIVE_MODEL}" \
    --data-jsonl "${DATA_FILE}" \
    --steps "${STEPS:-150}" \
    --eval-every "${EVAL_EVERY:-25}"
fi

if [[ "${ACTION}" == "--launch" ]]; then
  exec torchrun --nproc_per_node="${NPROC_PER_NODE}" -m verl.trainer.fsdp_sft_trainer \
    data.train_files="data/${METHOD}_train.parquet" \
    model.partial_pretrain="${MODEL}" \
    data.max_length="${MAX_SEQ_LEN}" \
    optim.lr="${LR}" \
    trainer.total_epochs="${EPOCHS}" \
    ulysses_sequence_parallel_size=2 \
    trainer.default_local_dir="${OUTPUT_DIR}"
fi

echo "[Error] Unknown action '${ACTION}'. Use --dry-run, --smoke, or --launch." >&2
exit 1
