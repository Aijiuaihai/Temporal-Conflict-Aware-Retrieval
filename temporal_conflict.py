"""
Heuristic temporal/conflict-aware reranking utilities for A-MEM.

The implementation is intentionally lightweight: it avoids extra model calls
and external NLP packages so it can run with small local LLMs and existing
LoCoMo caches.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import math
import re


STOPWORDS = {
    "about", "after", "again", "against", "also", "answer", "because",
    "before", "being", "based", "been", "between", "caroline", "could",
    "conversation", "date", "does", "doing", "during", "following", "from",
    "have", "into", "just", "know", "like", "melanie", "memory", "mentioned",
    "question", "short", "speaker", "that", "their", "there", "these",
    "they", "this", "turn", "what", "when", "where", "which", "while",
    "with", "would", "your", "carolinesays", "melaniesays",
}

TEMPORAL_TERMS = {
    "when", "date", "day", "week", "month", "year", "yesterday", "today",
    "tomorrow", "before", "after", "later", "earlier", "recent", "recently",
    "last", "next", "current", "currently", "now", "then", "latest",
}

UPDATE_SENSITIVE_TERMS = {
    "current", "currently", "now", "still", "latest", "recent", "recently",
    "relationship", "status", "preference", "prefer", "favorite", "likes",
    "live", "lives", "living", "work", "works", "job", "plan", "plans",
    "planning", "going", "is", "are", "does", "do",
}

CHANGE_MARKERS = {
    "changed", "switch", "switched", "instead", "rather", "now", "currently",
    "anymore", "no longer", "not anymore", "used to", "broke up", "break up",
    "started", "stopped", "quit", "moved", "moving", "decided", "cancelled",
    "canceled", "rescheduled", "postponed", "updated", "new", "latest",
}

NEGATION_TERMS = {"not", "never", "no", "none", "without", "hardly"}


@dataclass
class TemporalConflictConfig:
    alpha: float = 1.0
    beta: float = 0.25
    gamma: float = 0.15
    delta: float = 0.35
    candidate_multiplier: int = 3
    min_candidate_pool: int = 20
    conflict_overlap_threshold: float = 0.30
    disable_temporal: bool = False
    disable_conflict: bool = False
    disable_link: bool = False
    latest_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_memory_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    candidates = [
        "%I:%M %p on %d %B, %Y",
        "%I:%M%p on %d %B, %Y",
        "%H:%M on %d %B, %Y",
        "%d %B, %Y",
        "%d %B %Y",
        "%B %d, %Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y%m%d%H%M",
    ]
    normalized = re.sub(
        r"\b([ap])\.?m\.?\b",
        lambda match: match.group(1).upper() + "M",
        text,
        flags=re.I,
    )
    for fmt in candidates:
        try:
            return datetime.strptime(normalized, fmt)
        except ValueError:
            continue
    match = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", text)
    if match:
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(" ".join(match.groups()), fmt)
            except ValueError:
                continue
    return None


def text_tokens(text: Any) -> List[str]:
    return [
        tok for tok in re.findall(r"[A-Za-z][A-Za-z0-9_-]*", str(text).lower())
        if len(tok) > 2 and tok not in STOPWORDS
    ]


def salient_terms(text: Any, max_terms: int = 12) -> List[str]:
    seen = set()
    terms = []
    for token in text_tokens(text):
        if token not in seen:
            seen.add(token)
            terms.append(token)
        if len(terms) >= max_terms:
            break
    return terms


def token_jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    set_a = set(a)
    set_b = set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def extract_speaker(content: str) -> Optional[str]:
    match = re.search(r"speaker\s+([A-Za-z][A-Za-z0-9_-]*)\s*says", content, re.I)
    if match:
        return match.group(1).lower()
    match = re.search(r"^\s*([A-Za-z][A-Za-z0-9_-]*)\s*:", content)
    if match:
        return match.group(1).lower()
    return None


def query_features(query: str, category: Optional[int] = None) -> Dict[str, Any]:
    tokens = set(text_tokens(query))
    lower = str(query).lower()
    temporal = bool(tokens & TEMPORAL_TERMS) or category == 2
    latest = any(term in lower for term in ("current", "currently", "now", "latest", "still", "recent"))
    update_sensitive = latest or bool(tokens & UPDATE_SENSITIVE_TERMS)
    explicit_date = bool(
        re.search(r"\b\d{4}\b", lower) or
        re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", lower)
    )
    return {
        "tokens": tokens,
        "temporal": temporal,
        "latest": latest,
        "update_sensitive": update_sensitive,
        "explicit_date": explicit_date,
    }


def ensure_temporal_metadata(memory: Any, sequence_id: Optional[int] = None) -> Dict[str, Any]:
    timestamp = getattr(memory, "timestamp", None)
    parsed = parse_memory_datetime(timestamp)
    content = getattr(memory, "content", "")
    existing = getattr(memory, "temporal_metadata", None)
    metadata = dict(existing) if isinstance(existing, dict) else {}
    metadata.update({
        "timestamp_raw": timestamp,
        "timestamp_iso": parsed.isoformat() if parsed else None,
        "timestamp_confidence": 1.0 if parsed else 0.0,
        "sequence_id": sequence_id if sequence_id is not None else metadata.get("sequence_id"),
        "speaker": metadata.get("speaker") or extract_speaker(content),
        "salient_terms": metadata.get("salient_terms") or salient_terms(
            " ".join([
                str(content),
                str(getattr(memory, "context", "")),
                " ".join(getattr(memory, "keywords", []) or []),
                " ".join(getattr(memory, "tags", []) or []),
            ])
        ),
        "change_markers": [
            marker for marker in sorted(CHANGE_MARKERS)
            if marker in str(content).lower()
        ],
    })
    setattr(memory, "temporal_metadata", metadata)
    if not hasattr(memory, "source_id"):
        setattr(memory, "source_id", None)
    if not hasattr(memory, "session_id"):
        setattr(memory, "session_id", None)
    if not hasattr(memory, "turn_index"):
        setattr(memory, "turn_index", None)
    if not hasattr(memory, "invalidated_by"):
        setattr(memory, "invalidated_by", [])
    if not hasattr(memory, "conflict_group"):
        setattr(memory, "conflict_group", None)
    return metadata


def enrich_memory(
    memory: Any,
    sequence_id: int,
    source_id: Optional[str] = None,
    session_id: Optional[int] = None,
    turn_index: Optional[int] = None,
) -> Any:
    if source_id and not getattr(memory, "source_id", None):
        setattr(memory, "source_id", source_id)
    if session_id is not None and getattr(memory, "session_id", None) is None:
        setattr(memory, "session_id", session_id)
    if turn_index is not None and getattr(memory, "turn_index", None) is None:
        setattr(memory, "turn_index", turn_index)
    ensure_temporal_metadata(memory, sequence_id)
    return memory


def temporal_sort_key(memory: Any, fallback_index: int) -> Tuple[int, float]:
    metadata = ensure_temporal_metadata(memory, fallback_index)
    parsed = parse_memory_datetime(metadata.get("timestamp_raw"))
    if parsed:
        return 1, parsed.timestamp()
    sequence_id = metadata.get("sequence_id")
    if sequence_id is None:
        sequence_id = fallback_index
    return 0, float(sequence_id)


def recency_norm(memory: Any, all_memories: Sequence[Any], index: int) -> float:
    if len(all_memories) <= 1:
        return 1.0
    keys = [temporal_sort_key(mem, i) for i, mem in enumerate(all_memories)]
    min_key = min(key[1] for key in keys)
    max_key = max(key[1] for key in keys)
    current = temporal_sort_key(memory, index)[1]
    if math.isclose(min_key, max_key):
        return index / max(1, len(all_memories) - 1)
    return (current - min_key) / (max_key - min_key)


def temporal_relevance(memory: Any, all_memories: Sequence[Any], index: int,
                       query: str, category: Optional[int]) -> float:
    features = query_features(query, category)
    metadata = ensure_temporal_metadata(memory, index)
    timestamp_confidence = float(metadata.get("timestamp_confidence") or 0.0)
    recency = recency_norm(memory, all_memories, index)
    timestamp_text = str(metadata.get("timestamp_raw") or "").lower()
    query_lower = str(query).lower()

    if features["explicit_date"]:
        overlap = token_jaccard(text_tokens(query_lower), text_tokens(timestamp_text))
        return min(1.0, 0.35 + 0.45 * timestamp_confidence + 0.20 * overlap)
    if features["latest"]:
        return min(1.0, 0.25 * timestamp_confidence + 0.75 * recency)
    if features["temporal"]:
        return min(1.0, timestamp_confidence)
    return min(1.0, 0.30 * timestamp_confidence + 0.70 * 0.5)


def link_score(memory: Any, max_degree: int) -> float:
    links = getattr(memory, "links", None) or []
    if not links or max_degree <= 0:
        return 0.0
    return min(1.0, len(links) / max_degree)


def has_change_marker(memory: Any) -> bool:
    metadata = ensure_temporal_metadata(memory)
    if metadata.get("change_markers"):
        return True
    lower = str(getattr(memory, "content", "")).lower()
    return any(marker in lower for marker in CHANGE_MARKERS)


def negation_profile(memory: Any) -> int:
    tokens = set(text_tokens(getattr(memory, "content", "")))
    return 1 if tokens & NEGATION_TERMS else 0


def potential_conflict(a: Any, b: Any, threshold: float) -> Tuple[bool, float, List[str]]:
    meta_a = ensure_temporal_metadata(a)
    meta_b = ensure_temporal_metadata(b)
    speaker_a = meta_a.get("speaker")
    speaker_b = meta_b.get("speaker")
    terms_a = set(meta_a.get("salient_terms") or [])
    terms_b = set(meta_b.get("salient_terms") or [])
    overlap = token_jaccard(terms_a, terms_b)
    shared = sorted(terms_a & terms_b)
    same_speaker = bool(speaker_a and speaker_a == speaker_b)
    changed = has_change_marker(a) or has_change_marker(b)
    negation_flip = negation_profile(a) != negation_profile(b)
    is_conflict = overlap >= threshold and (same_speaker or overlap >= threshold + 0.15)
    if is_conflict and (changed or negation_flip):
        return True, min(1.0, overlap + 0.25), shared[:8]
    if is_conflict:
        return True, min(0.65, overlap), shared[:8]
    return False, 0.0, shared[:8]


def conflict_penalty(memory: Any, index: int, all_memories: Sequence[Any],
                     query: str, category: Optional[int],
                     threshold: float) -> Tuple[float, List[int], List[str]]:
    features = query_features(query, category)
    current_key = temporal_sort_key(memory, index)
    later_conflicts: List[int] = []
    conflict_terms: List[str] = []
    max_strength = 0.0

    for other_idx, other in enumerate(all_memories):
        if other_idx == index:
            continue
        other_key = temporal_sort_key(other, other_idx)
        if other_key <= current_key:
            continue
        is_conflict, strength, shared = potential_conflict(memory, other, threshold)
        if not is_conflict:
            continue
        later_conflicts.append(other_idx)
        conflict_terms.extend(shared)
        max_strength = max(max_strength, strength)

    if not later_conflicts:
        return 0.0, [], []

    if features["latest"] or features["update_sensitive"]:
        scale = 1.0
    elif features["temporal"] and not features["latest"]:
        scale = 0.35
    else:
        scale = 0.65

    unique_terms = []
    for term in conflict_terms:
        if term not in unique_terms:
            unique_terms.append(term)
    return min(1.0, max_strength * scale), later_conflicts[:5], unique_terms[:8]


def normalize_similarity(raw_similarity: float) -> float:
    if raw_similarity is None:
        return 0.0
    return max(0.0, min(1.0, float(raw_similarity)))


def rerank_memories(
    query: str,
    scored_indices: Sequence[Tuple[int, float]],
    all_memories: Sequence[Any],
    k: int,
    config: TemporalConflictConfig,
    original_query: Optional[str] = None,
    category: Optional[int] = None,
) -> List[Dict[str, Any]]:
    scoring_query = original_query or query
    max_degree = max((len(getattr(mem, "links", None) or []) for mem in all_memories), default=0)
    traces: List[Dict[str, Any]] = []

    for semantic_rank, (index, raw_similarity) in enumerate(scored_indices, start=1):
        if index < 0 or index >= len(all_memories):
            continue
        memory = all_memories[index]
        ensure_temporal_metadata(memory, index)
        semantic = normalize_similarity(raw_similarity)
        temporal = 0.0 if config.disable_temporal else temporal_relevance(
            memory, all_memories, index, scoring_query, category
        )
        links = 0.0 if config.disable_link else link_score(memory, max_degree)
        penalty, conflict_indices, conflict_terms = (
            (0.0, [], []) if config.disable_conflict else conflict_penalty(
                memory, index, all_memories, scoring_query, category,
                config.conflict_overlap_threshold,
            )
        )
        if config.latest_only and conflict_indices:
            penalty = max(penalty, 1.0)

        score = (
            config.alpha * semantic +
            config.beta * temporal +
            config.gamma * links -
            config.delta * penalty
        )
        traces.append({
            "memory_index": index,
            "semantic_rank": semantic_rank,
            "semantic_similarity": raw_similarity,
            "semantic_score": semantic,
            "temporal_relevance": temporal,
            "link_score": links,
            "conflict_penalty": penalty,
            "conflict_with_later_indices": conflict_indices,
            "conflict_terms": conflict_terms,
            "final_score": score,
            "source_id": getattr(memory, "source_id", None),
            "timestamp": getattr(memory, "timestamp", None),
        })

    traces.sort(key=lambda item: item["final_score"], reverse=True)
    return traces[:k]


WEEKDAY_TO_INT = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


def format_day(dt: datetime) -> str:
    return f"{dt.day} {dt.strftime('%B')} {dt.year}"


def format_month(dt: datetime) -> str:
    return f"{dt.strftime('%B')} {dt.year}"


def add_months(dt: datetime, months: int) -> datetime:
    month_index = dt.month - 1 + months
    year = dt.year + month_index // 12
    month = month_index % 12 + 1
    return dt.replace(year=year, month=month, day=1)


def previous_weekday(dt: datetime, weekday: int) -> datetime:
    days = (dt.weekday() - weekday) % 7
    if days == 0:
        days = 7
    return dt - timedelta(days=days)


def next_weekday(dt: datetime, weekday: int) -> datetime:
    days = (weekday - dt.weekday()) % 7
    if days == 0:
        days = 7
    return dt + timedelta(days=days)


def extract_memory_blocks(raw_context: str) -> List[Dict[str, Any]]:
    """Parse the compact memory text used in prompts into block dictionaries."""
    blocks = []
    text = raw_context or ""
    pattern = re.compile(
        r"memory index:(?P<index>\d+)"
        r"(?P<body>.*?)(?=\nmemory index:\d+|\Z)",
        re.S,
    )
    for rank, match in enumerate(pattern.finditer(text), start=1):
        body = match.group("body")
        source_match = re.search(r"source id:\s*([A-Za-z0-9:._-]+)", body)
        time_match = re.search(r"talk start time:\s*(.*?)\s*memory content:", body, re.S)
        content_match = re.search(r"memory content:\s*(.*?)\s*memory context:", body, re.S)
        score_match = re.search(r"retrieval score:\s*([0-9.]+)", body)
        timestamp = time_match.group(1).strip() if time_match else ""
        content = content_match.group(1).strip() if content_match else body.strip()
        blocks.append({
            "rank": rank,
            "memory_index": int(match.group("index")),
            "source_id": source_match.group(1) if source_match else None,
            "timestamp": timestamp,
            "timestamp_dt": parse_memory_datetime(timestamp),
            "content": content,
            "retrieval_score": float(score_match.group(1)) if score_match else 0.0,
        })
    return blocks


def relative_time_signal(text: str) -> Optional[str]:
    lower = str(text).lower()
    if re.search(r"\byesterday\b", lower):
        return "yesterday"
    if re.search(r"\btomorrow\b", lower):
        return "tomorrow"
    if re.search(r"\btoday\b", lower):
        return "today"
    if re.search(r"\blast year\b", lower):
        return "last_year"
    if re.search(r"\bnext year\b", lower):
        return "next_year"
    if re.search(r"\blast month\b", lower):
        return "last_month"
    if re.search(r"\bnext month\b", lower):
        return "next_month"
    if re.search(r"\bthis month\b", lower):
        return "this_month"
    if re.search(r"\blast week(?:end)?\b", lower):
        return "last_week"
    if re.search(r"\bnext week(?:end)?\b", lower):
        return "next_week"
    match = re.search(r"\b(\d+|one|two|three|four|five|six|seven)\s+days?\s+ago\b", lower)
    if match:
        return f"{match.group(1)}_days_ago"
    match = re.search(r"\b(?:last|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", lower)
    if match:
        direction = "last" if "last" in match.group(0) else "next"
        return f"{direction}_{match.group(1)}"
    return None


def word_number_to_int(value: str) -> Optional[int]:
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
    }
    if value.isdigit():
        return int(value)
    return words.get(value.lower())


def apply_relative_signal(signal: str, anchor: datetime) -> Optional[str]:
    if signal == "yesterday":
        return format_day(anchor - timedelta(days=1))
    if signal == "tomorrow":
        return format_day(anchor + timedelta(days=1))
    if signal == "today":
        return format_day(anchor)
    if signal == "last_year":
        return str(anchor.year - 1)
    if signal == "next_year":
        return str(anchor.year + 1)
    if signal == "last_month":
        return format_month(add_months(anchor, -1))
    if signal == "next_month":
        return format_month(add_months(anchor, 1))
    if signal == "this_month":
        return format_month(anchor)
    if signal == "last_week":
        return f"The week before {format_day(anchor)}"
    if signal == "next_week":
        return f"The week after {format_day(anchor)}"
    match = re.match(r"(.+)_days_ago", signal)
    if match:
        days = word_number_to_int(match.group(1))
        if days is not None:
            return format_day(anchor - timedelta(days=days))
    match = re.match(r"(last|next)_(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", signal)
    if match:
        direction, weekday_name = match.groups()
        weekday = WEEKDAY_TO_INT[weekday_name]
        if direction == "last":
            return format_day(previous_weekday(anchor, weekday))
        return format_day(next_weekday(anchor, weekday))
    return None


def has_absolute_date(text: str) -> bool:
    lower = str(text).lower()
    if re.search(r"\b\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*,?\s+\d{4}\b", lower):
        return True
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", lower):
        return True
    return False


def choose_temporal_grounding_block(question: str, answer: str,
                                    raw_context: str) -> Optional[Dict[str, Any]]:
    blocks = extract_memory_blocks(raw_context)
    if not blocks:
        return None

    q_terms = set(text_tokens(question)) - TEMPORAL_TERMS
    a_signal = relative_time_signal(answer)
    best_block = None
    best_score = float("-inf")
    for block in blocks:
        if not block["timestamp_dt"]:
            continue
        content = block["content"]
        content_terms = set(text_tokens(content))
        overlap = len(q_terms & content_terms)
        signal = relative_time_signal(content)
        signal_bonus = 0.0
        if signal and a_signal and signal == a_signal:
            signal_bonus = 3.0
        elif signal:
            signal_bonus = 1.0
        answer_bonus = 1.0 if str(answer).lower() in content.lower() else 0.0
        rank_bonus = 1.0 / max(1, block["rank"])
        score = overlap + signal_bonus + answer_bonus + rank_bonus + block["retrieval_score"]
        if score > best_score:
            best_score = score
            best_block = block
    return best_block


def normalize_temporal_answer(question: str, answer: str,
                              raw_context: str) -> Tuple[str, Dict[str, Any]]:
    """Normalize relative temporal answers against retrieved evidence timestamps."""
    original = str(answer).strip()
    info = {
        "enabled": True,
        "changed": False,
        "original_answer": original,
        "normalized_answer": original,
        "signal": None,
        "anchor_timestamp": None,
        "source_id": None,
    }
    if not original:
        return original, info

    block = choose_temporal_grounding_block(question, original, raw_context)
    answer_signal = relative_time_signal(original)
    if not answer_signal:
        return original, info
    block_signal = relative_time_signal(block.get("content", "")) if block else None
    if has_absolute_date(original):
        signal = answer_signal
    else:
        signal = block_signal or answer_signal
    if not signal or not block or not block.get("timestamp_dt"):
        return original, info

    normalized = apply_relative_signal(signal, block["timestamp_dt"])
    if not normalized:
        return original, info

    info.update({
        "changed": normalized.strip().lower() != original.strip().lower(),
        "normalized_answer": normalized,
        "signal": signal,
        "anchor_timestamp": block.get("timestamp"),
        "source_id": block.get("source_id"),
    })
    return normalized, info
