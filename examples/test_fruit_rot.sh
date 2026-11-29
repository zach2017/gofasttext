#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${GO_DIR}"

MODEL_PATH="result/fruit_rot.bin"
TEST_FILE="examples/fruit_rot.test"
INTERACTIVE=0
AUTO_TRAIN=0
SINGLE_QUERY=""

usage() {
  cat <<EOF
Usage: ./examples/test_fruit_rot.sh [options]

Options:
  --model <path>         Path to trained .bin or .ftz model (default: result/fruit_rot.bin)
  --train                Automatically run train_fruit_rot.sh if the model does not exist
  --query "<text>"       Classify a single fruit description and exit
  -i, --interactive      Enter interactive mode to type fruit characteristics and guess freshness
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_PATH="$2"
      shift 2
      ;;
    --train)
      AUTO_TRAIN=1
      shift
      ;;
    --query)
      SINGLE_QUERY="$2"
      shift 2
      ;;
    -i|--interactive)
      INTERACTIVE=1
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

format_verdict() {
  case "$1" in
    __label__fresh)    echo "FRESH    (safe to eat)" ;;
    __label__overripe) echo "OVERRIPE (still edible - eat or bake soon)" ;;
    __label__rotten)   echo "ROTTEN   (spoiled - discard)" ;;
    *)                 echo "$1" ;;
  esac
}

predict_pretty() {
  local text="$1"
  local raw
  raw="$(printf '%s\n' "${text}" | ./fasttext predict-prob "${MODEL_PATH}" - 3)"
  # Parse "<lbl1> <p1> <lbl2> <p2> <lbl3> <p3>"
  read -r l1 p1 l2 p2 l3 p3 <<< "${raw}"
  local verdict
  verdict="$(format_verdict "${l1}")"
  local pct1 pct2 pct3
  pct1="$(awk -v p="${p1:-0}" 'BEGIN { printf "%.1f%%", p * 100 }')"
  pct2="$(awk -v p="${p2:-0}" 'BEGIN { printf "%.1f%%", p * 100 }')"
  pct3="$(awk -v p="${p3:-0}" 'BEGIN { printf "%.1f%%", p * 100 }')"
  printf "    Verdict: %-44s (confidence: %s)\n" "${verdict}" "${pct1}"
  printf "    Scores : %s=%s  |  %s=%s  |  %s=%s\n" \
    "${l1#__label__}" "${pct1}" \
    "${l2#__label__}" "${pct2}" \
    "${l3#__label__}" "${pct3}"
}

# Ensure binary exists
if [[ ! -x "./fasttext" ]]; then
  info "Go fasttext binary not found; building ./fasttext..."
  go build -o fasttext ./cmd/fasttext
fi

# Ensure trained model exists
if [[ ! -f "${MODEL_PATH}" ]]; then
  if [[ "${AUTO_TRAIN}" -eq 1 ]]; then
    info "Model ${MODEL_PATH} not found. Running ./examples/train_fruit_rot.sh first..."
    ./examples/train_fruit_rot.sh
  else
    echo "[ERROR] Trained model not found at: ${MODEL_PATH}" >&2
    echo "        Run ./examples/train_fruit_rot.sh first, or pass --train." >&2
    exit 1
  fi
fi

# Fast path for single --query
if [[ -n "${SINGLE_QUERY}" ]]; then
  info "Model: ${MODEL_PATH}"
  echo "  Input  : ${SINGLE_QUERY}"
  predict_pretty "${SINGLE_QUERY}"
  exit 0
fi

banner "Fruit Freshness & Rot Classifier - Evaluation & Examples"
info "Model under test: ${MODEL_PATH}"
info "Held-out test set: ${TEST_FILE}"

# Step 1: Overall held-out evaluation
banner "Step 1/3: Held-Out Test Set Metrics (fasttext test)"
info "Evaluating top-1 Precision (P@1) and Recall (R@1) across all unseen test examples..."
./fasttext test "${MODEL_PATH}" "${TEST_FILE}"

# Step 2: Per-label metrics
banner "Step 2/3: Per-Class Precision, Recall & F1-Score (fasttext test-label)"
info "Breaking down accuracy individually for fresh, overripe, and rotten classes..."
./fasttext test-label "${MODEL_PATH}" "${TEST_FILE}"

# Step 3: Curated examples covering normal cases, tricky edge cases, and typos
banner "Step 3/3: Example Predictions (Normal, Edge Cases & Typos)"
info "Running unseen human-style descriptions through predict-prob..."

PASS_COUNT=0
TOTAL_EXAMPLES=0

run_example() {
  local category="$1"
  local expected="$2"
  local description="$3"
  TOTAL_EXAMPLES=$((TOTAL_EXAMPLES + 1))

  local raw
  raw="$(printf '%s\n' "${description}" | ./fasttext predict-prob "${MODEL_PATH}" - 3)"
  read -r top_label top_prob _ <<< "${raw}"

  local status="PASS"
  if [[ "${top_label}" == "${expected}" ]]; then
    PASS_COUNT=$((PASS_COUNT + 1))
  else
    status="MISS (expected ${expected})"
  fi

  echo ""
  echo "  [${category}] ${status}"
  echo "  Input  : \"${description}\""
  predict_pretty "${description}"
}

# Normal fresh examples
run_example "Fresh" "__label__fresh" \
  "bright red crisp apple smooth shiny skin smells clean and sweet"
run_example "Fresh" "__label__fresh" \
  "heavy orange with firm vibrant peel fresh citrus smell no soft spots"

# Tricky fresh examples (look unusual, but completely fresh!)
run_example "Edge Case - Natural Bloom" "__label__fresh" \
  "blueberries firm dry deep blue with natural dusty white waxy bloom clean smell"
run_example "Edge Case - Dark Avocado" "__label__fresh" \
  "hass avocado dark bumpy skin yields gently to thumb press bright green creamy inside"
run_example "Edge Case - Pear Russeting" "__label__fresh" \
  "pear with natural brown russet speckles on firm crisp skin mild sweet scent"

# Overripe examples (still edible / baking, NOT rotten)
run_example "Overripe - Banana Bread" "__label__overripe" \
  "banana peel covered in brown sugar freckles very soft sweet smell no mold"
run_example "Overripe - Slightly Bruised" "__label__overripe" \
  "peach very soft slightly bruised rich sweet fragrance no fuzz no slime"
run_example "Overripe - Wrinkled Skin" "__label__overripe" \
  "red apple slightly wrinkled dull skin soft mealy bite mild sweet smell no rot"

# Rotten examples
run_example "Rotten - Mold & Ooze" "__label__rotten" \
  "strawberries leaking wet red juice with white fuzzy mold near the stem"
run_example "Rotten - Fermented Odor" "__label__rotten" \
  "apple has dark sunken wet brown spot smells strongly like vinegar and alcohol"
run_example "Rotten - Citrus Mold" "__label__rotten" \
  "orange feels soft and spongy with powdery green mold on rind musty odor"
run_example "Rotten - Bad Avocado" "__label__rotten" \
  "avocado feels hollow and mushy gray black stringy flesh rancid sour odor"

# Typo & casual phrasing resilience (powered by char n-grams -minn 3 -maxn 5)
run_example "Typo Resilience" "__label__rotten" \
  "mushy slimy strawbery with green fuz smells like vinegr and fruit flys"
run_example "Casual Phrasing" "__label__overripe" \
  "bananna getting really soft lots of brown spots smells super sweet not moldy"

echo ""
info "Curated example scorecard: ${PASS_COUNT}/${TOTAL_EXAMPLES} matched expected label."

# Optional interactive mode
if [[ "${INTERACTIVE}" -eq 1 ]]; then
  banner "Interactive Fruit Rot Guesser"
  info "Describe what you see, feel, or smell on a piece of fruit."
  info "Examples:"
  info "  - firm green apple shiny skin smells clean"
  info "  - soft brown spotted banana smells sweet no mold"
  info "  - mushy leaking strawberries with white fuzz smells sour"
  info "Type 'quit' or press Ctrl+D to exit."
  echo ""
  while true; do
    printf "Fruit characteristics> "
    if ! IFS= read -r line; then
      echo ""
      break
    fi
    [[ -z "${line}" ]] && continue
    [[ "${line}" == "quit" || "${line}" == "exit" ]] && break
    predict_pretty "${line}"
    echo ""
  done
fi
