#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

SAMPLE_DIR="data/sample"
SAMPLE_C_DIR=""
JOERN_JSON_DIR=""
VUL_LINES_JSON=""

W2V_OUT_DIR="checkpoints/word2vec/sample"
W2V_NAME="sample_wordvectors.kv"
W2V_MODEL_NAME="sample_word2vec.model"
VECTOR_SIZE="128"
W2V_EPOCHS="10"
W2V_WORKERS="1"
SEED="42"

PROCESSED_ROOT="data/processed"
DATASET_NAME="sample"
SHARD_SIZE="128"
LABEL_MODE="vul_lines"

SKIP_W2V="0"
SKIP_PREPROCESS="0"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/prepare/prepare_sample_data.sh [options]

This script assumes that a sampled dataset has already been prepared under
data/sample/. It does not sample files from the full public datasets and does
not run Joern extraction.

Expected default inputs:
  data/sample/c/             sampled C functions
  data/sample/joern_json/    pre-exported Joern JSON files
  data/sample/vul_lines.json vulnerable-line annotations for the sampled files

Pipeline:
  train_word2vec.py
  -> data_preprocessing.py

Options:
  --sample-dir PATH          Sample data root. Default: data/sample
  --sample-c-dir PATH        Sampled .c directory. Default: <sample-dir>/c
  --joern-json-dir PATH      Joern JSON directory. Default: <sample-dir>/joern_json
  --vul-lines-json PATH      Vulnerable-line JSON. Default: <sample-dir>/vul_lines.json

  --w2v-out-dir PATH         Word2Vec output directory. Default: checkpoints/word2vec/sample
  --w2v-epochs N             Word2Vec epochs. Default: 10
  --w2v-workers N            Word2Vec workers. Default: 1
  --vector-size N            Word2Vec vector size. Default: 128
  --seed N                   Word2Vec seed. Default: 42

  --processed-root PATH      Processed data root. Default: data/processed
  --dataset-name NAME        Processed dataset name. Default: sample
  --shard-size N             Samples per shard. Default: 128
  --label-mode MODE          filename or vul_lines. Default: vul_lines

  --skip-w2v                 Reuse existing Word2Vec file
  --skip-preprocess          Stop before sharded preprocessing
  -h, --help                 Show this help

Example:
  bash scripts/prepare/prepare_sample_data.sh

  bash scripts/prepare/prepare_sample_data.sh \
    --sample-dir data/sample \
    --w2v-epochs 10 \
    --shard-size 128
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sample-dir) SAMPLE_DIR="$2"; shift 2 ;;
    --sample-c-dir) SAMPLE_C_DIR="$2"; shift 2 ;;
    --joern-json-dir) JOERN_JSON_DIR="$2"; shift 2 ;;
    --vul-lines-json) VUL_LINES_JSON="$2"; shift 2 ;;
    --w2v-out-dir) W2V_OUT_DIR="$2"; shift 2 ;;
    --w2v-epochs) W2V_EPOCHS="$2"; shift 2 ;;
    --w2v-workers) W2V_WORKERS="$2"; shift 2 ;;
    --vector-size) VECTOR_SIZE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --processed-root) PROCESSED_ROOT="$2"; shift 2 ;;
    --dataset-name) DATASET_NAME="$2"; shift 2 ;;
    --shard-size) SHARD_SIZE="$2"; shift 2 ;;
    --label-mode) LABEL_MODE="$2"; shift 2 ;;
    --skip-w2v) SKIP_W2V="1"; shift ;;
    --skip-preprocess) SKIP_PREPROCESS="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[prepare] Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${SAMPLE_C_DIR}" ]]; then
  SAMPLE_C_DIR="${SAMPLE_DIR}/c"
fi
if [[ -z "${JOERN_JSON_DIR}" ]]; then
  JOERN_JSON_DIR="${SAMPLE_DIR}/joern_json"
fi
if [[ -z "${VUL_LINES_JSON}" ]]; then
  VUL_LINES_JSON="${SAMPLE_DIR}/vul_lines.json"
fi

W2V_PATH="${W2V_OUT_DIR}/${W2V_NAME}"

echo "[prepare] REGCAM root: ${ROOT_DIR}"
echo "[prepare] sample C dir: ${SAMPLE_C_DIR}"
echo "[prepare] Joern JSON dir: ${JOERN_JSON_DIR}"
echo "[prepare] vulnerable-line JSON: ${VUL_LINES_JSON}"
echo "[prepare] Word2Vec path: ${W2V_PATH}"
echo "[prepare] processed cache: ${PROCESSED_ROOT}/${DATASET_NAME}"

if [[ ! -d "${SAMPLE_C_DIR}" ]]; then
  echo "[prepare] ERROR: sampled C directory not found: ${SAMPLE_C_DIR}" >&2
  exit 1
fi
if [[ ! -d "${JOERN_JSON_DIR}" ]]; then
  echo "[prepare] ERROR: Joern JSON directory not found: ${JOERN_JSON_DIR}" >&2
  exit 1
fi
if [[ ! -f "${VUL_LINES_JSON}" ]]; then
  echo "[prepare] ERROR: vulnerable-line JSON not found: ${VUL_LINES_JSON}" >&2
  exit 1
fi

echo "[prepare] Checking sampled input counts"
python - <<PY
from pathlib import Path
c_count = len(list(Path("${SAMPLE_C_DIR}").glob("*.c")))
json_count = len(list(Path("${JOERN_JSON_DIR}").glob("*.json")))
print(f"[prepare] C files: {c_count}")
print(f"[prepare] Joern JSON files: {json_count}")
if c_count == 0:
    raise SystemExit("[prepare] ERROR: no sampled C files were found.")
if json_count == 0:
    raise SystemExit("[prepare] ERROR: no Joern JSON files were found.")
PY

if [[ "${SKIP_W2V}" == "0" ]]; then
  echo "[prepare] Step 1/2: training sample Word2Vec"
  rm -rf "${W2V_OUT_DIR}"
  mkdir -p "${W2V_OUT_DIR}"

  python scripts/prepare/train_word2vec.py \
    --mode single \
    --input-dir "${JOERN_JSON_DIR}" \
    --output-dir "${W2V_OUT_DIR}" \
    --wv-name "${W2V_NAME}" \
    --model-name "${W2V_MODEL_NAME}" \
    --vector-size "${VECTOR_SIZE}" \
    --epochs "${W2V_EPOCHS}" \
    --workers "${W2V_WORKERS}" \
    --seed "${SEED}"
else
  echo "[prepare] Step 1/2: skipped Word2Vec training"
fi

if [[ "${SKIP_PREPROCESS}" == "0" ]]; then
  if [[ ! -f "${W2V_PATH}" ]]; then
    echo "[prepare] ERROR: Word2Vec file not found: ${W2V_PATH}" >&2
    echo "[prepare] Either run without --skip-w2v or provide an existing file at this path." >&2
    exit 1
  fi

  echo "[prepare] Step 2/2: generating sharded REGCAM sample cache"
  rm -rf "${PROCESSED_ROOT}/${DATASET_NAME}"

  python src/regcam/data_preprocessing.py \
    --c_dir "${SAMPLE_C_DIR}" \
    --js_dir "${JOERN_JSON_DIR}" \
    --vul_lines "${VUL_LINES_JSON}" \
    --w2v_path "${W2V_PATH}" \
    --dataset_name "${DATASET_NAME}" \
    --output_dir "${PROCESSED_ROOT}" \
    --shard_size "${SHARD_SIZE}" \
    --label_mode "${LABEL_MODE}" \
    --overwrite

  echo "[prepare] Processed cache summary"
  python - <<PY
import json
import torch
from pathlib import Path

root = Path("${PROCESSED_ROOT}/${DATASET_NAME}")
meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=False)
print("[prepare] num_samples:", meta["num_samples"])
print("[prepare] num_failed_files:", meta.get("num_failed_files"))
print("[prepare] num_shards:", len(meta["shard_files"]))
print("[prepare] labels:", {x: meta["labels"].count(x) for x in sorted(set(meta["labels"]))})
print("[prepare] samples_with_positive_region:", sum(meta["has_pos_region"]))
with (root / "manifest.json").open("r", encoding="utf-8") as f:
    manifest = json.load(f)
print("[prepare] manifest class_counts:", manifest.get("class_counts"))
PY
else
  echo "[prepare] Step 2/2: skipped sharded preprocessing"
fi

echo "[prepare] Done."
