#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

DATA_PATH="data/processed/sample"
BATCH_SIZE="2"
CONTRAST_VAL_BATCH_SIZE="2"
EVAL_BATCH_SIZE="2"
MAX_EPOCHS="1"
CONTRAST_EPOCHS="1"
CLS_EPOCHS="1"
NUM_PRETRAIN_REGIONS="3"
NUM_WORKERS="0"

# Use all validation batches for the sample run.
CONTRAST_LIMIT_VAL_BATCHES="1.0"
CLS_LIMIT_VAL_BATCHES="1.0"

GPUS=""
CPU="0"
DISABLE_RESOURCE_MONITOR="1"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/smoke_test.sh [options]

Runs a short end-to-end REGCAM smoke test:
  contrastive pretraining -> classification training -> final testing

Options:
  --data-path PATH              Sharded cache path. Default: data/processed/sample
  --batch-size N                Train batch size. Default: 2
  --contrast-val-batch-size N   Contrastive validation batch size. Default: 2
  --eval-batch-size N           Classification validation/test batch size. Default: 2
  --max-epochs N                Legacy max epoch value passed to ModelArgs. Default: 1
  --contrast-epochs N           Contrastive pretraining epochs. Default: 1
  --cls-epochs N                Classification epochs. Default: 1
  --num-pretrain-regions N     Number of regions sampled per function during pretraining. Default: 3
  --num-workers N               DataLoader workers. Default: 0
  --gpus "0"                   Use specified GPU(s), e.g. "0" or "0 1".
                               If omitted, main.py defaults to GPU 0 when CUDA is available.
  --cpu                         Force CPU.
  --contrast-limit-val-batches X  Fraction in (0,1] for validation batches. Default: 1.0.
                                  For tiny sample datasets, keep 1.0 or use at least 1/num_val_batches.
  --cls-limit-val-batches X       Fraction in (0,1] for validation batches. Default: 1.0.
                                  For tiny sample datasets, keep 1.0 or use at least 1/num_val_batches.
  --enable-resource-monitor     Enable resource monitor debug output.
  -h, --help                    Show this help

Examples:
  bash scripts/smoke_test.sh

  bash scripts/smoke_test.sh --gpus "1"

  bash scripts/smoke_test.sh --cpu

  bash scripts/smoke_test.sh --batch-size 4

Note:
  Avoid --contrast-limit-val-batches 0.1 on very small samples. Lightning may
  compute 0.1 * num_val_batches < 1 and abort before training.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-path) DATA_PATH="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --contrast-val-batch-size) CONTRAST_VAL_BATCH_SIZE="$2"; shift 2 ;;
    --eval-batch-size) EVAL_BATCH_SIZE="$2"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="$2"; shift 2 ;;
    --contrast-epochs) CONTRAST_EPOCHS="$2"; shift 2 ;;
    --cls-epochs) CLS_EPOCHS="$2"; shift 2 ;;
    --num-pretrain-regions) NUM_PRETRAIN_REGIONS="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --cpu) CPU="1"; shift ;;
    --contrast-limit-val-batches) CONTRAST_LIMIT_VAL_BATCHES="$2"; shift 2 ;;
    --cls-limit-val-batches) CLS_LIMIT_VAL_BATCHES="$2"; shift 2 ;;
    --enable-resource-monitor) DISABLE_RESOURCE_MONITOR="0"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[smoke] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -f "${DATA_PATH}/meta.pt" ]]; then
  echo "[smoke] ERROR: expected sharded cache at ${DATA_PATH}, but meta.pt was not found." >&2
  echo "[smoke] Run: bash scripts/prepare/prepare_sample_data.sh" >&2
  exit 1
fi

python - <<PY
from decimal import Decimal, InvalidOperation

for name, value in {
    "contrast-limit-val-batches": "${CONTRAST_LIMIT_VAL_BATCHES}",
    "cls-limit-val-batches": "${CLS_LIMIT_VAL_BATCHES}",
}.items():
    try:
        v = Decimal(str(value))
    except InvalidOperation:
        raise SystemExit(f"[smoke] ERROR: --{name} must be numeric, got {value!r}")
    if v <= 0:
        raise SystemExit(f"[smoke] ERROR: --{name} must be > 0, got {value}")
    if v < Decimal("0.2"):
        print(
            f"[smoke] WARNING: --{name}={value} may be too small for tiny sample datasets. "
            "If Lightning aborts with 'limit_val_batches ... < 1', rerun with 1.0."
        )
PY

CMD=(
  python src/regcam/main.py
  --data_path "${DATA_PATH}"
  --batch_size "${BATCH_SIZE}"
  --contrast_val_batch_size "${CONTRAST_VAL_BATCH_SIZE}"
  --eval_batch_size "${EVAL_BATCH_SIZE}"
  --max_epochs "${MAX_EPOCHS}"
  --contrast_epochs "${CONTRAST_EPOCHS}"
  --cls_epochs "${CLS_EPOCHS}"
  --num_pretrain_regions "${NUM_PRETRAIN_REGIONS}"
  --num_workers "${NUM_WORKERS}"
  --contrast_limit_val_batches "${CONTRAST_LIMIT_VAL_BATCHES}"
  --cls_limit_val_batches "${CLS_LIMIT_VAL_BATCHES}"
)

if [[ "${DISABLE_RESOURCE_MONITOR}" == "1" ]]; then
  CMD+=(--disable_resource_monitor)
fi

if [[ "${CPU}" == "1" ]]; then
  CMD+=(--cpu)
elif [[ -n "${GPUS}" ]]; then
  read -r -a GPU_ARRAY <<< "${GPUS}"
  CMD+=(--gpus "${GPU_ARRAY[@]}")
fi

echo "[smoke] Running command:"
printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"

echo "[smoke] Done."
