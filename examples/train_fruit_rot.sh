#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${GO_DIR}"

TRAIN_FILE="examples/fruit_rot.train"
VALID_FILE="examples/fruit_rot.valid"
OUTPUT_PREFIX="result/fruit_rot"

# Default hyperparameters (can be overridden via environment variables)
EPOCH="${EPOCH:-30}"
LR="${LR:-0.5}"
DIM="${DIM:-50}"
WORD_NGRAMS="${WORD_NGRAMS:-2}"
MINN="${MINN:-3}"
MAXN="${MAXN:-5}"
BUCKET="${BUCKET:-50000}"
MIN_COUNT="${MIN_COUNT:-1}"
THREAD="${THREAD:-1}"
SEED="${SEED:-42}"
LOSS="${LOSS:-softmax}"

AUTOTUNE=0
AUTOTUNE_DURATION=10
QUANTIZE=0

usage() {
  cat <<EOF
Usage: ./examples/train_fruit_rot.sh [options]

Options:
  --autotune [seconds]   Run hyperparameter autotuning against ${VALID_FILE} (default: 10s)
  --quantize             Also compress the trained model into a .ftz quantized model
  -h, --help             Show this help message

Environment overrides:
  EPOCH (30), LR (0.5), DIM (50), WORD_NGRAMS (2), MINN (3), MAXN (5),
  BUCKET (50000), MIN_COUNT (1), THREAD (1), SEED (42), LOSS (softmax)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --autotune)
      AUTOTUNE=1
      if [[ $# -gt 1 && "$2" =~ ^[0-9]+$ ]]; then
        AUTOTUNE_DURATION="$2"
        shift
      fi
      shift
      ;;
    --quantize)
      QUANTIZE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

banner() {
  echo ""
  echo "======================================================================"
  echo "  $1"
  echo "======================================================================"
}

info() {
  echo "[INFO] $1"
}

banner "Fruit Freshness & Rot Classifier - Training Pipeline"

info "Working directory: ${GO_DIR}"
info "Training dataset:  ${TRAIN_FILE}"
info "Validation set:    ${VALID_FILE}"
info "Model output base: ${OUTPUT_PREFIX}"

# Step 1: Inspect the training data
banner "Step 1/4: Inspecting Training Dataset"
TOTAL_LINES="$(wc -l < "${TRAIN_FILE}" | tr -d ' ')"
FRESH_COUNT="$(grep -c '^__label__fresh ' "${TRAIN_FILE}")"
OVERRIPE_COUNT="$(grep -c '^__label__overripe ' "${TRAIN_FILE}")"
ROTTEN_COUNT="$(grep -c '^__label__rotten ' "${TRAIN_FILE}")"

info "Total training examples: ${TOTAL_LINES}"
info "  __label__fresh    : ${FRESH_COUNT} examples (firm, vibrant, clean smell, safe to eat)"
info "  __label__overripe : ${OVERRIPE_COUNT} examples (very soft, speckled/wrinkled, sweet smell, eat/bake soon)"
info "  __label__rotten   : ${ROTTEN_COUNT} examples (mold, slime, oozing, sour/fermented/foul odor, discard)"
echo ""
info "Sample rows from ${TRAIN_FILE}:"
grep -m 1 '^__label__fresh ' "${TRAIN_FILE}" | sed 's/^/    /'
grep -m 1 '^__label__overripe ' "${TRAIN_FILE}" | sed 's/^/    /'
grep -m 1 '^__label__rotten ' "${TRAIN_FILE}" | sed 's/^/    /'

# Step 2: Build Go fasttext CLI
banner "Step 2/4: Building Go fastText Binary"
info "Compiling ./cmd/fasttext -> ${GO_DIR}/fasttext ..."
go build -o fasttext ./cmd/fasttext
info "Build complete."

# Step 3: Train the supervised classifier
mkdir -p result
banner "Step 3/4: Training Supervised Model"

if [[ "${AUTOTUNE}" -eq 1 ]]; then
  info "Mode: Hyperparameter Autotuning (duration=${AUTOTUNE_DURATION}s)"
  info "Autotune searches lr, epoch, dim, wordNgrams, minn/maxn, and bucket"
  info "to maximize F1 score on ${VALID_FILE}."
  echo ""
  ./fasttext supervised \
    -input "${TRAIN_FILE}" \
    -output "${OUTPUT_PREFIX}" \
    -autotune-validation "${VALID_FILE}" \
    -autotune-duration "${AUTOTUNE_DURATION}" \
    -thread "${THREAD}" \
    -seed "${SEED}"
else
  info "Mode: Standard supervised training with the following settings:"
  info "  -loss ${LOSS}        : multi-class probability distribution over all 3 labels"
  info "  -epoch ${EPOCH}            : passes over the training corpus"
  info "  -lr ${LR}             : initial learning rate (decays linearly to 0)"
  info "  -dim ${DIM}             : word/subword embedding vector size"
  info "  -wordNgrams ${WORD_NGRAMS}       : captures 2-word phrases like 'no mold', 'white fuzz', 'brown freckles'"
  info "  -minn ${MINN} -maxn ${MAXN}     : character subwords (3..5 chars) for typo & suffix resilience"
  info "  -bucket ${BUCKET}      : hash buckets for word n-grams and character subwords"
  info "  -minCount ${MIN_COUNT}         : keep all words appearing at least ${MIN_COUNT} time(s)"
  info "  -thread ${THREAD} -seed ${SEED}  : deterministic training"
  echo ""
  ./fasttext supervised \
    -input "${TRAIN_FILE}" \
    -output "${OUTPUT_PREFIX}" \
    -loss "${LOSS}" \
    -epoch "${EPOCH}" \
    -lr "${LR}" \
    -dim "${DIM}" \
    -wordNgrams "${WORD_NGRAMS}" \
    -minn "${MINN}" \
    -maxn "${MAXN}" \
    -bucket "${BUCKET}" \
    -minCount "${MIN_COUNT}" \
    -thread "${THREAD}" \
    -seed "${SEED}"
fi

# Optional quantization
if [[ "${QUANTIZE}" -eq 1 ]]; then
  echo ""
  info "Quantizing model to reduce disk/memory footprint (${OUTPUT_PREFIX}.ftz)..."
  ./fasttext quantize \
    -output "${OUTPUT_PREFIX}" \
    -input "${TRAIN_FILE}" \
    -qnorm \
    -retrain \
    -epoch 5 \
    -cutoff 1000 \
    -dsub 2 \
    -thread "${THREAD}"
fi

# Step 4: Summarize output artifacts
banner "Step 4/4: Training Summary & Artifacts"
for artifact in "${OUTPUT_PREFIX}.bin" "${OUTPUT_PREFIX}.vec" "${OUTPUT_PREFIX}.ftz"; do
  if [[ -f "${artifact}" ]]; then
    SIZE_HUMAN="$(ls -lh "${artifact}" | awk '{print $5}')"
    info "Saved: ${artifact} (${SIZE_HUMAN})"
  fi
done

echo ""
info "Training complete! Next, test the model and run example predictions with:"
echo "    ./examples/test_fruit_rot.sh"
echo "    ./examples/test_fruit_rot.sh --interactive"
