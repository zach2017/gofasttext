#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${GO_DIR}"

mkdir -p result

echo "=== Building Go fasttext binary ==="
go build -o fasttext ./cmd/fasttext

echo ""
echo "=== Training Robust Fruit Freshness / Rot Classifier ==="
./fasttext supervised \
  -input examples/fruit_rot.train \
  -output result/fruit_rot \
  -epoch 30 \
  -lr 0.5 \
  -dim 50 \
  -wordNgrams 2 \
  -minn 3 \
  -maxn 5 \
  -bucket 50000 \
  -minCount 1 \
  -thread 1 \
  -seed 42

echo ""
echo "=== Evaluating on Held-Out Test Set ==="
./fasttext test result/fruit_rot.bin examples/fruit_rot.test
./fasttext test-label result/fruit_rot.bin examples/fruit_rot.test

echo ""
echo "=== Sample Predictions (Including Tricky Edge Cases) ==="
SAMPLES=(
  "firm crisp red apple shiny skin smells clean"
  "blueberries with natural dusty white bloom dry and firm"
  "banana covered in brown freckles very soft smells sweet no mold"
  "avocado dark bumpy skin slight give bright green creamy inside"
  "avocado mushy hollow gray stringy inside rancid sour smell"
  "strawberries leaking wet juice white fuzzy mold near stem"
  "orange with green powdery mold soft rind smells musty"
  "peach very soft bruised smells super sweet no fuzz"
  "apple has sunken brown wet spot smells like vinegar"
)

for s in "${SAMPLES[@]}"; do
  pred="$(echo "${s}" | ./fasttext predict-prob result/fruit_rot.bin - 3)"
  printf "  Input: %s\n    -> %s\n" "${s}" "${pred}"
done

if [[ "${1:-}" == "--interactive" || "${1:-}" == "-i" ]]; then
  echo ""
  echo "=== Interactive Fruit Rot Detector ==="
  echo "Describe what you see, feel, or smell (e.g. 'soft brown banana smells sweet' or 'mushy apple with green fuzz smells sour')."
  echo "Type 'quit' or press Ctrl+D to exit."
  echo ""
  while true; do
    printf "Fruit characteristics> "
    if ! IFS= read -r line; then
      echo ""
      break
    fi
    [[ -z "${line}" ]] && continue
    [[ "${line}" == "quit" || "${line}" == "exit" ]] && break
    echo "${line}" | ./fasttext predict-prob result/fruit_rot.bin - 3
  done
fi
