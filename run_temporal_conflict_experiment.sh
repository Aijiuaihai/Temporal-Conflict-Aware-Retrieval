#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${DATASET:-data/locomo10.json}"
MODEL="${MODEL:-qwen3.5:4b}"
BACKEND="${BACKEND:-ollama}"
EMBEDDING_BACKEND="${EMBEDDING_BACKEND:-ollama}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-locusai/all-minilm-l6-v2:latest}"
RATIO="${RATIO:-0.1}"
RETRIEVE_K="${RETRIEVE_K:-10}"

mkdir -p outputs logs

COMMON_ARGS=(
  --backend "$BACKEND"
  --model "$MODEL"
  --dataset "$DATASET"
  --ratio "$RATIO"
  --retrieve_k "$RETRIEVE_K"
  --embedding_backend "$EMBEDDING_BACKEND"
  --embedding_model "$EMBEDDING_MODEL"
)

echo "[1/2] Running baseline A-MEM"
"$PYTHON_BIN" test_advanced_robust.py \
  "${COMMON_ARGS[@]}" \
  --memory_mode baseline \
  --output outputs/baseline_result.json \
  2>&1 | tee logs/baseline_result.log

echo "[2/2] Running temporal-conflict-aware retrieval"
"$PYTHON_BIN" test_advanced_robust.py \
  "${COMMON_ARGS[@]}" \
  --memory_mode temporal_conflict \
  --output outputs/temporal_conflict_result.json \
  2>&1 | tee logs/temporal_conflict_result.log

echo "[3/3] Running temporal-conflict-aware retrieval + temporal answer normalization"
"$PYTHON_BIN" test_advanced_robust.py \
  "${COMMON_ARGS[@]}" \
  --memory_mode temporal_conflict \
  --enable_temporal_answer_normalization \
  --output outputs/temporal_conflict_norm_result.json \
  2>&1 | tee logs/temporal_conflict_norm_result.log

echo "Summary"
"$PYTHON_BIN" scripts/analyze_memory_errors.py \
  outputs/baseline_result.json outputs/temporal_conflict_result.json \
  outputs/temporal_conflict_norm_result.json \
  --summary --limit 5
