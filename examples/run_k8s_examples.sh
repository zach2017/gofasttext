#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${GO_DIR}"

mkdir -p result

echo "=== Building Go fasttext binary ==="
go build -o fasttext ./cmd/fasttext

echo ""
echo "=== 1. Training Kubernetes Errors Classifier ==="
./fasttext supervised \
  -input examples/k8s_errors.train \
  -output result/k8s_errors \
  -epoch 30 \
  -lr 0.5 \
  -dim 50 \
  -wordNgrams 2 \
  -bucket 50000 \
  -minCount 1 \
  -thread 1 \
  -seed 42

echo ""
echo "=== Evaluating Kubernetes Errors Classifier ==="
./fasttext test result/k8s_errors.bin examples/k8s_errors.test
./fasttext test-label result/k8s_errors.bin examples/k8s_errors.test

echo ""
echo "=== Sample Predictions on Unseen Kubernetes Errors ==="
cat <<'EOF' | ./fasttext predict-prob result/k8s_errors.bin - 2
Warning Failed Failed to pull image ghcr.io/acme/api:v9.9.9 manifest unknown
Last State Terminated Reason OOMKilled Exit Code 137 exceeded 2Gi memory limit
Warning FailedMount MountVolume.SetUp failed for volume pvc-pgdata timed out waiting for the condition
Error from server (Forbidden): secrets is forbidden: User "ci-bot" cannot get resource "secrets"
Warning FailedScheduling 0/8 nodes are available 8 Insufficient cpu
EOF

echo ""
echo "=== 2. Training kubectl Log Responses Classifier ==="
./fasttext supervised \
  -input examples/kubectl_logs.train \
  -output result/kubectl_logs \
  -epoch 30 \
  -lr 0.5 \
  -dim 50 \
  -wordNgrams 2 \
  -bucket 50000 \
  -minCount 1 \
  -thread 1 \
  -seed 42

echo ""
echo "=== Evaluating kubectl Log Responses Classifier ==="
./fasttext test result/kubectl_logs.bin examples/kubectl_logs.test
./fasttext test-label result/kubectl_logs.bin examples/kubectl_logs.test

echo ""
echo "=== Sample Predictions on Unseen kubectl Logs ==="
cat <<'EOF' | ./fasttext predict-prob result/kubectl_logs.bin - 2
2026-11-28T13:00:01Z ERROR pq FATAL too many clients already database connection pool exhausted
2026-11-28T13:00:02Z WARN HTTP 429 Too Many Requests rate limit exceeded retry-after 30s
2026-11-28T13:00:03Z FATAL panic runtime error invalid memory address or nil pointer dereference
2026-11-28T13:00:04Z ERROR dial tcp lookup billing.prod.svc.cluster.local on 10.96.0.10:53 no such host
Error from server (NotFound): pods "frontend-99x" not found
EOF

echo ""
echo "=== 3. Autotune Example (5s budget on kubectl_logs) ==="
./fasttext supervised \
  -input examples/kubectl_logs.train \
  -output result/kubectl_logs_autotuned \
  -autotune-validation examples/kubectl_logs.valid \
  -autotune-duration 5 \
  -thread 1 \
  -seed 42
./fasttext test result/kubectl_logs_autotuned.bin examples/kubectl_logs.test
