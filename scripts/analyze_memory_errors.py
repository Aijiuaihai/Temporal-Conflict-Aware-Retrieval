#!/usr/bin/env python
"""Analyze A-MEM result files and retrieval/evidence diagnostics."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List


METRIC_NAMES = ["exact_match", "f1", "rouge1_f", "rougeL_f", "bleu1", "meteor"]
DIAG_NAMES = [
    "supporting_memory_recall_at_k",
    "temporal_consistency",
    "conflict_hit_rate",
    "outdated_memory_usage_rate",
    "evidence_coverage",
    "answer_evidence_consistency",
]


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_from_aggregate(data: Dict[str, Any], metric_name: str) -> float:
    return float(
        data.get("aggregate_metrics", {})
        .get("overall", {})
        .get(metric_name, {})
        .get("mean", 0.0)
    )


def mean_from_diagnostics(data: Dict[str, Any], metric_name: str) -> float:
    return float(
        data.get("aggregate_diagnostics", {})
        .get(metric_name, {})
        .get("mean", 0.0)
    )


def result_label(path: Path, data: Dict[str, Any]) -> str:
    mode = data.get("memory_mode") or data.get("memory_layer") or "unknown"
    model = data.get("model") or "model"
    return f"{path.name} ({mode}, {model})"


def print_summary(paths: Iterable[Path]):
    rows = []
    for path in paths:
        data = load_json(path)
        row = {
            "file": path.name,
            "mode": data.get("memory_mode", data.get("memory_layer", "")),
            "questions": data.get("total_questions", 0),
        }
        for metric in METRIC_NAMES:
            row[metric] = mean_from_aggregate(data, metric)
        for metric in DIAG_NAMES:
            row[metric] = mean_from_diagnostics(data, metric)
        rows.append(row)

    if not rows:
        print("No result files found.")
        return

    headers = ["file", "mode", "questions", *METRIC_NAMES, *DIAG_NAMES]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        values = []
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        print("| " + " | ".join(values) + " |")


def compact_context(raw_context: str, max_chars: int = 500) -> str:
    text = re.sub(r"\s+", " ", raw_context or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def top_trace_items(trace: List[Dict[str, Any]], limit: int = 5) -> str:
    parts = []
    for item in trace[:limit]:
        source_id = item.get("source_id") or "?"
        score = float(item.get("final_score") or item.get("semantic_similarity") or 0.0)
        penalty = float(item.get("conflict_penalty") or 0.0)
        parts.append(f"{source_id}@{score:.3f}/conf{penalty:.2f}")
    return ", ".join(parts)


def iter_error_rows(data: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for idx, item in enumerate(data.get("individual_results", []), start=1):
        metrics = item.get("metrics", {})
        diagnostics = item.get("diagnostics", {})
        yield {
            "rank": idx,
            "sample_id": item.get("sample_id"),
            "category": item.get("category"),
            "question": item.get("question"),
            "prediction": item.get("prediction"),
            "reference": item.get("reference"),
            "evidence": ",".join(item.get("evidence", []) or []),
            "f1": float(metrics.get("f1", 0.0)),
            "exact_match": float(metrics.get("exact_match", 0.0)),
            "supporting_recall": float(diagnostics.get("supporting_memory_recall_at_k", 0.0)),
            "evidence_coverage": float(diagnostics.get("evidence_coverage", 0.0)),
            "temporal_consistency": float(diagnostics.get("temporal_consistency", 0.0)),
            "outdated_usage": float(diagnostics.get("outdated_memory_usage_rate", 0.0)),
            "answer_evidence_consistency": float(
                diagnostics.get("answer_evidence_consistency", 0.0)
            ),
            "top_trace": top_trace_items(item.get("retrieval_trace", [])),
            "raw_context": compact_context(item.get("raw_context", "")),
        }


def print_errors(path: Path, limit: int):
    data = load_json(path)
    rows = sorted(iter_error_rows(data), key=lambda row: (row["f1"], row["exact_match"]))
    print(f"\n## {result_label(path, data)}")
    for row in rows[:limit]:
        print(f"\n[{row['rank']}] category={row['category']} f1={row['f1']:.4f}")
        print(f"Q: {row['question']}")
        print(f"Pred: {row['prediction']}")
        print(f"Gold: {row['reference']}")
        print(f"Gold evidence: {row['evidence']}")
        print(
            "Diagnostics: "
            f"recall={row['supporting_recall']:.2f}, "
            f"coverage={row['evidence_coverage']:.2f}, "
            f"temporal={row['temporal_consistency']:.2f}, "
            f"outdated={row['outdated_usage']:.2f}, "
            f"ans-evidence={row['answer_evidence_consistency']:.2f}"
        )
        print(f"Top retrieved: {row['top_trace']}")
        print(f"Context: {row['raw_context']}")


def write_csv(path: Path, output_csv: Path):
    data = load_json(path)
    rows = list(iter_error_rows(data))
    if not rows:
        return
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output_csv}")


def expand_paths(patterns: List[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        matches = [Path(item) for item in glob.glob(pattern)]
        if matches:
            paths.extend(matches)
        else:
            paths.append(Path(pattern))
    return [path for path in paths if path.exists()]


def main():
    parser = argparse.ArgumentParser(description="Analyze A-MEM memory QA errors")
    parser.add_argument("results", nargs="+", help="Result JSON path(s) or glob(s)")
    parser.add_argument("--summary", action="store_true", help="Print compact metric summary")
    parser.add_argument("--limit", type=int, default=20, help="Number of worst errors to print")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV export path")
    args = parser.parse_args()

    paths = expand_paths(args.results)
    if args.summary:
        print_summary(paths)

    for path in paths:
        print_errors(path, args.limit)
        if args.csv:
            output_csv = Path(args.csv)
            if len(paths) > 1:
                output_csv = output_csv.with_name(f"{path.stem}_{output_csv.name}")
            write_csv(path, output_csv)


if __name__ == "__main__":
    main()
