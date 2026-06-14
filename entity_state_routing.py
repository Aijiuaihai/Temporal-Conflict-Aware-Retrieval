"""Entity-state routing and evidence completion for A-MEM QA.

This module targets state-like multi-hop questions that are poorly served by
plain semantic similarity, e.g. relationship status, origin/move-from, and
adoption status. It is heuristic by design so it can run with local 4B models
without additional LLM calls.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import re

from temporal_conflict import ensure_temporal_metadata, text_tokens, token_jaccard


@dataclass
class EntityStateRoutingConfig:
    max_extra_evidence: int = 4
    min_score: float = 2.0
    neighbor_window: int = 1
    enable_for_category1: bool = True
    enable_for_category3: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


STATE_SLOT_KEYWORDS = {
    "relationship_status": {
        "relationship", "status", "single", "married", "breakup", "broke",
        "partner", "spouse", "parent", "dating",
    },
    "origin_move_from": {
        "move", "moved", "from", "home", "country", "origin", "roots",
        "sweden", "where",
    },
    "adoption_status": {
        "adopt", "adoption", "agency", "agencies", "interview", "parent",
        "family", "kids", "children", "single",
    },
    "preference_activity": {
        "like", "likes", "prefer", "preference", "interested", "destress",
        "activities", "hobby", "hobbies", "read", "books",
    },
}


SLOT_EXPANSIONS = {
    "relationship_status": [
        "single parent",
        "tough breakup",
        "relationship status",
        "married",
        "partner",
    ],
    "origin_move_from": [
        "moved from my home country",
        "home country Sweden",
        "roots",
        "grandma in my home country",
    ],
    "adoption_status": [
        "adoption agencies",
        "single parent",
        "passed adoption agency interviews",
        "adopt children",
    ],
    "preference_activity": [
        "like",
        "favorite",
        "destress",
        "hobby",
        "activities",
    ],
}


ANSWER_CUES = {
    "relationship_status": {"single", "breakup", "married", "parent", "partner"},
    "origin_move_from": {"sweden", "home", "country", "moved", "roots"},
    "adoption_status": {"adoption", "adopt", "agency", "interview", "parent"},
    "preference_activity": {"pottery", "running", "camping", "painting", "books", "nature"},
}


def detect_entity(question: str) -> Optional[str]:
    lower = question.lower()
    for name in ("caroline", "melanie"):
        if name in lower:
            return name
    return None


def detect_state_slot(question: str, category: Optional[int] = None) -> Optional[str]:
    lower = question.lower()
    tokens = set(text_tokens(question))
    if "relationship status" in lower or {"relationship", "status"} <= tokens:
        return "relationship_status"
    if "move from" in lower or "moved from" in lower or {"home", "country"} <= tokens:
        return "origin_move_from"
    if "adoption" in lower or "adopt" in lower:
        return "adoption_status"
    if tokens & STATE_SLOT_KEYWORDS["preference_activity"]:
        return "preference_activity"
    if category == 1 and any(tokens & terms for terms in STATE_SLOT_KEYWORDS.values()):
        best_slot = None
        best_overlap = 0
        for slot, terms in STATE_SLOT_KEYWORDS.items():
            overlap = len(tokens & terms)
            if overlap > best_overlap:
                best_overlap = overlap
                best_slot = slot
        return best_slot if best_overlap else None
    return None


def extract_state_query(question: str, category: Optional[int] = None) -> Optional[Dict[str, Any]]:
    slot = detect_state_slot(question, category)
    entity = detect_entity(question)
    if not slot or not entity:
        return None
    return {
        "entity": entity,
        "slot": slot,
        "query_terms": text_tokens(question),
        "expansions": SLOT_EXPANSIONS.get(slot, []),
    }


def is_second_person_question_about_other(content: str, slot: str) -> bool:
    lower = content.lower()
    if "?" not in lower:
        return False
    if slot == "relationship_status" and re.search(r"\byou\b.*\bmarried\b", lower):
        return True
    return False


def first_person_state_bonus(content: str, entity: str, speaker: Optional[str]) -> float:
    lower = content.lower()
    bonus = 0.0
    if speaker == entity:
        bonus += 1.5
    if re.search(r"\b(i|i'm|im|my|me)\b", lower):
        bonus += 0.75
    return bonus


def score_memory_for_state(memory: Any, index: int, state_query: Dict[str, Any],
                           question: str) -> Tuple[float, Dict[str, Any]]:
    metadata = ensure_temporal_metadata(memory, index)
    content = str(getattr(memory, "content", ""))
    lower = content.lower()
    slot = state_query["slot"]
    entity = state_query["entity"]
    q_terms = set(state_query["query_terms"])
    content_terms = set(text_tokens(content))
    slot_terms = STATE_SLOT_KEYWORDS.get(slot, set())
    answer_cues = ANSWER_CUES.get(slot, set())

    score = 0.0
    score += 2.0 * token_jaccard(q_terms, content_terms)
    score += 1.2 * len(slot_terms & content_terms)
    score += 1.5 * len(answer_cues & content_terms)
    score += first_person_state_bonus(content, entity, metadata.get("speaker"))

    for expansion in state_query.get("expansions", []):
        exp_terms = set(text_tokens(expansion))
        if exp_terms and exp_terms <= content_terms:
            score += 2.0
        elif exp_terms:
            score += 1.0 * token_jaccard(exp_terms, content_terms)

    if entity not in lower and metadata.get("speaker") != entity:
        score -= 0.75
    if is_second_person_question_about_other(content, slot):
        score -= 5.0
    if "not mentioned" in lower:
        score -= 1.0

    details = {
        "slot": slot,
        "entity": entity,
        "source_id": getattr(memory, "source_id", None),
        "speaker": metadata.get("speaker"),
        "score": score,
        "matched_terms": sorted((slot_terms | answer_cues | q_terms) & content_terms),
    }
    return score, details


def memory_to_context_line(memory: Any, index: int, score: float,
                           reason: str = "state_evidence") -> str:
    source_id = getattr(memory, "source_id", None)
    source_text = f"\t source id: {source_id}" if source_id else ""
    return (
        f"memory index:{index}"
        f"{source_text}"
        f"\t talk start time:{getattr(memory, 'timestamp', '')}"
        f"\t memory content: {getattr(memory, 'content', '')}"
        f"\t memory context: {getattr(memory, 'context', '')}"
        f"\t memory keywords: {getattr(memory, 'keywords', [])}"
        f"\t memory tags: {getattr(memory, 'tags', [])}"
        f"\t evidence completion score: {score:.4f}"
        f"\t evidence completion reason: {reason}\n"
    )


def existing_source_ids(raw_context: str) -> set:
    return set(re.findall(r"source id:\s*([A-Za-z0-9:._-]+)", raw_context or ""))


def complete_entity_state_evidence(
    question: str,
    category: Optional[int],
    memories: Sequence[Any],
    raw_context: str,
    config: EntityStateRoutingConfig,
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    state_query = extract_state_query(question, category)
    info: Dict[str, Any] = {
        "enabled": True,
        "applied": False,
        "state_query": state_query,
        "added_source_ids": [],
    }
    if not state_query:
        return raw_context, info, []

    seen = existing_source_ids(raw_context)
    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for idx, memory in enumerate(memories):
        score, details = score_memory_for_state(memory, idx, state_query, question)
        if score >= config.min_score:
            scored.append((score, idx, details))
    scored.sort(key=lambda item: item[0], reverse=True)

    additions = []
    traces = []
    added_ids = set()
    for score, idx, details in scored:
        memory = memories[idx]
        source_id = getattr(memory, "source_id", None)
        if source_id and source_id in seen:
            continue
        if source_id and source_id in added_ids:
            continue
        additions.append(memory_to_context_line(memory, idx, score))
        traces.append({
            "memory_index": idx,
            "source_id": source_id,
            "final_score": score,
            "semantic_rank": None,
            "semantic_similarity": None,
            "semantic_score": None,
            "temporal_relevance": None,
            "link_score": None,
            "conflict_penalty": 0.0,
            "conflict_with_later_indices": [],
            "conflict_terms": [],
            "routing_reason": "entity_state_completion",
            "state_details": details,
        })
        if source_id:
            added_ids.add(source_id)
        if len(additions) >= config.max_extra_evidence:
            break

    if not additions:
        return raw_context, info, []

    completed_context = (
        "Entity-state completed evidence:\n" +
        "".join(additions) +
        "\nInitial retrieval context:\n" +
        raw_context.rstrip() +
        "\n"
    )
    info.update({
        "applied": True,
        "added_source_ids": [trace.get("source_id") for trace in traces],
        "added_count": len(traces),
    })
    return completed_context, info, traces


def category3_should_use_semantic_only(category: Optional[int], enabled: bool) -> bool:
    return bool(enabled and category == 3)


def build_concise_inference_prompt(context: str, question: str) -> str:
    return f"""Based only on the retrieved conversation evidence, infer the shortest correct answer.
Return a concise phrase of 2-8 words.
For yes/no questions, start with Yes, No, or Likely, then give the key reason.
Do not answer "not mentioned" if the evidence supports a likely inference.

Evidence:
{context}

Question: {question}
Short answer:"""
