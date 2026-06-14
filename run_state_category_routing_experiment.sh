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
  --memory_mode temporal_conflict
  --tc_min_candidate_pool 50
)

echo "[1/1] Running temporal-conflict + grounding + entity-state/category-aware routing"
"$PYTHON_BIN" test_advanced_robust.py \
  "${COMMON_ARGS[@]}" \
  --enable_temporal_answer_normalization \
  --enable_entity_state_routing \
  --enable_category_aware_routing \
  --category3_retrieve_k 15 \
  --output outputs/entity_state_category_routing_result.json \
  2>&1 | tee logs/entity_state_category_routing.log

echo "Summary"
"$PYTHON_BIN" scripts/analyze_memory_errors.py \
  outputs/baseline_result.json \
  outputs/temporal_conflict_norm_result.json \
  outputs/entity_state_category_routing_result.json \
  --summary --limit 5
