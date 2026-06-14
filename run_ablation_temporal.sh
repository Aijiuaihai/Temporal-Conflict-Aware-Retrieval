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
)

run_variant() {
  local name="$1"
  shift
  local output="outputs/ablation_${name}.json"
  echo "Running ablation: ${name}"
  "$PYTHON_BIN" test_advanced_robust.py \
    "${COMMON_ARGS[@]}" \
    "$@" \
    --output "$output" \
    2>&1 | tee "logs/ablation_${name}.log"
}

run_variant full
run_variant semantic_only --tc_beta 0 --tc_gamma 0 --tc_delta 0
run_variant no_temporal --tc_disable_temporal
run_variant no_conflict --tc_disable_conflict
run_variant no_link --tc_disable_link
run_variant latest_only --tc_latest_only
run_variant self_check --enable_evidence_self_check
run_variant answer_norm --enable_temporal_answer_normalization
run_variant self_check_answer_norm --enable_evidence_self_check --enable_temporal_answer_normalization
run_variant entity_state --enable_temporal_answer_normalization --enable_entity_state_routing
run_variant category_aware --enable_temporal_answer_normalization --enable_category_aware_routing --category3_retrieve_k 15
run_variant state_category --enable_temporal_answer_normalization --enable_entity_state_routing --enable_category_aware_routing --category3_retrieve_k 15

"$PYTHON_BIN" scripts/analyze_memory_errors.py outputs/ablation_*.json --summary --limit 5

"$PYTHON_BIN" - <<'PY'
import glob
import json
from pathlib import Path

summary = []
for file_name in sorted(glob.glob("outputs/ablation_*.json")):
    path = Path(file_name)
    if path.name == "ablation_result.json":
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    overall = data.get("aggregate_metrics", {}).get("overall", {})
    diagnostics = data.get("aggregate_diagnostics", {})
    summary.append({
        "file": path.name,
        "memory_mode": data.get("memory_mode"),
        "config": data.get("temporal_conflict_config"),
        "enable_evidence_self_check": data.get("enable_evidence_self_check"),
        "metrics": {
            name: overall.get(name, {}).get("mean")
            for name in ["exact_match", "f1", "rouge1_f", "rougeL_f", "bleu1", "meteor"]
        },
        "diagnostics": {
            name: diagnostics.get(name, {}).get("mean")
            for name in [
                "supporting_memory_recall_at_k",
                "temporal_consistency",
                "conflict_hit_rate",
                "outdated_memory_usage_rate",
                "evidence_coverage",
                "answer_evidence_consistency",
            ]
        },
    })

Path("outputs").mkdir(exist_ok=True)
Path("outputs/ablation_result.json").write_text(
    json.dumps({"ablations": summary}, indent=2),
    encoding="utf-8",
)
print("Wrote outputs/ablation_result.json")
PY
