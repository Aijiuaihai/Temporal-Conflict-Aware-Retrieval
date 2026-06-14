"""
Evaluation harness using the robust memory layer (no JSON schema dependency).
Drop-in replacement for test_advanced.py.

Usage:
    python test_advanced_robust.py --backend openai --model gpt-4o-mini --dataset data/locomo10.json
    python test_advanced_robust.py --backend ollama --model qwen2.5:3b --dataset data/locomo10.json
"""

import os
os.environ.setdefault("AMEM_DISABLE_LOCAL_MODELS", "1")

from memory_layer_robust import RobustLLMController, RobustAgenticMemorySystem
from temporal_conflict import (
    TemporalConflictConfig,
    normalize_temporal_answer,
    text_tokens,
)
from entity_state_routing import (
    EntityStateRoutingConfig,
    build_concise_inference_prompt,
    category3_should_use_semantic_only,
    complete_entity_state_evidence,
)
from llm_text_parsers import (
    parse_plain_text_answer,
    parse_relevant_parts,
    parse_keywords_response,
)
import json
import argparse
import logging
import re
from typing import List, Dict, Optional
from pathlib import Path
import numpy as np
from load_dataset import load_locomo_dataset, QA, Turn, Session, Conversation
import statistics
from collections import defaultdict
import pickle
import random
from tqdm import tqdm
from utils import calculate_metrics, aggregate_metrics
from datetime import datetime

logger = logging.getLogger("amem_robust")


def safe_filename(value: str) -> str:
    """Return a Windows-safe name for logs and cache directories."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "default"


def safe_log_text(value: str) -> str:
    """Keep redirected Windows console logs from failing on emoji/non-BMP text."""
    return str(value).encode("gbk", errors="replace").decode("gbk")


def safe_output_path(script_dir: str, output: Optional[str]) -> Optional[str]:
    """Build an output path with a Windows-safe file name."""
    if not output:
        return None

    output_dir, output_name = os.path.split(output)
    output_name = safe_filename(output_name)
    if os.path.isabs(output):
        return os.path.join(output_dir, output_name)
    return os.path.join(script_dir, output_dir, output_name)


class RobustAdvancedMemAgent:
    """Agent using the robust memory system with plain-text LLM calls."""

    def __init__(self, model, backend, retrieve_k, temperature_c5,
                 sglang_host="http://localhost", sglang_port=30000,
                 embedding_backend="ollama", embedding_model="qwen3-embedding:8b",
                 ollama_host="http://localhost", ollama_port=11434,
                 memory_mode: str = "baseline",
                 temporal_conflict_config: Optional[TemporalConflictConfig] = None,
                 enable_evidence_self_check: bool = False,
                 enable_temporal_answer_normalization: bool = False,
                 enable_entity_state_routing: bool = False,
                 enable_category_aware_routing: bool = False,
                 entity_state_config: Optional[EntityStateRoutingConfig] = None,
                 category3_retrieve_k: Optional[int] = None):
        self.memory_system = RobustAgenticMemorySystem(
            model_name=embedding_model,
            llm_backend=backend,
            llm_model=model,
            sglang_host=sglang_host,
            sglang_port=sglang_port,
            embedding_backend=embedding_backend,
            ollama_host=ollama_host,
            ollama_port=ollama_port,
            memory_mode=memory_mode,
            temporal_conflict_config=temporal_conflict_config,
        )
        self.retriever_llm = RobustLLMController(
            backend=backend,
            model=model,
            api_key=None,
            sglang_host=sglang_host,
            sglang_port=sglang_port,
            ollama_host=ollama_host,
            ollama_port=ollama_port,
        )
        self.retrieve_k = retrieve_k
        self.temperature_c5 = temperature_c5
        self.memory_mode = memory_mode
        self.enable_evidence_self_check = enable_evidence_self_check
        self.enable_temporal_answer_normalization = enable_temporal_answer_normalization
        self.enable_entity_state_routing = enable_entity_state_routing
        self.enable_category_aware_routing = enable_category_aware_routing
        self.entity_state_config = entity_state_config or EntityStateRoutingConfig()
        self.category3_retrieve_k = category3_retrieve_k

    def add_memory(self, content, time=None, source_id=None,
                   session_id=None, turn_index=None):
        self.memory_system.add_note(
            content,
            time=time,
            source_id=source_id,
            session_id=session_id,
            turn_index=turn_index,
        )

    def retrieve_memory(self, content, k=10, original_query=None,
                        category=None, use_temporal=True):
        return self.memory_system.find_related_memories_raw(
            content,
            k=k,
            original_query=original_query,
            category=category,
            use_temporal=use_temporal,
        )

    def retrieve_memory_llm(self, memories_text, query):
        """Select relevant parts of conversation memories — plain text, no JSON schema."""
        prompt = f"""Given the following conversation memories and a question, select the most relevant parts of the conversation that would help answer the question. Include the date/time if available.

Conversation memories:
{memories_text}

Question: {query}

Return only the relevant parts of the conversation that would help answer this specific question.
If no parts are relevant, return the input unchanged."""

        response = self.retriever_llm.llm.get_completion(prompt)
        return parse_relevant_parts(response)

    def generate_query_llm(self, question):
        """Generate query keywords — plain text, no JSON schema."""
        prompt = f"""Given the following question, generate several keywords separated by commas.

Question: {question}

Keywords:"""

        response = self.retriever_llm.llm.get_completion(prompt)
        result = parse_keywords_response(response)
        logger.debug("generate_query_llm response: %s", result)
        return result

    def answer_question(self, question: str, category: int, answer: str) -> tuple:
        """Generate answer for a question — plain text, no JSON schema."""
        keywords = self.generate_query_llm(question)
        retrieval_query = keywords
        if self.memory_mode == "temporal_conflict":
            retrieval_query = f"{question} {keywords}"
        use_temporal_retrieval = True
        effective_retrieve_k = self.retrieve_k
        category3_semantic_only = category3_should_use_semantic_only(
            category, self.enable_category_aware_routing
        )
        if category3_semantic_only:
            use_temporal_retrieval = False
            effective_retrieve_k = self.category3_retrieve_k or self.retrieve_k
        raw_context = self.retrieve_memory(
            retrieval_query,
            k=effective_retrieve_k,
            original_query=question,
            category=category,
            use_temporal=use_temporal_retrieval,
        )
        retrieval_trace = list(self.memory_system.last_retrieval_trace)
        routing_info = {
            "category3_semantic_only": category3_semantic_only,
            "entity_state": {
                "enabled": self.enable_entity_state_routing,
                "applied": False,
            },
            "effective_retrieve_k": effective_retrieve_k,
            "use_temporal_retrieval": use_temporal_retrieval,
        }
        if self.enable_entity_state_routing and category == 1:
            raw_context, entity_info, extra_trace = complete_entity_state_evidence(
                question,
                category,
                list(self.memory_system.memories.values()),
                raw_context,
                self.entity_state_config,
            )
            routing_info["entity_state"] = entity_info
            if extra_trace:
                retrieval_trace.extend(extra_trace)
                self.memory_system.last_retrieval_trace = retrieval_trace
        context = raw_context

        assert category in [1, 2, 3, 4, 5]

        if category == 5:
            answer_tmp = list()
            if random.random() < 0.5:
                answer_tmp.append('Not mentioned in the conversation')
                answer_tmp.append(answer)
            else:
                answer_tmp.append(answer)
                answer_tmp.append('Not mentioned in the conversation')
            user_prompt = f"""Based on the context: {context}, answer the following question. {question}

Select the correct answer: {answer_tmp[0]} or {answer_tmp[1]}  Short answer:"""
            temperature = self.temperature_c5
        elif category == 2:
            user_prompt = f"""Based on the context: {context}, answer the following question. Use DATE of CONVERSATION to answer with an approximate date.
Please generate the shortest possible answer, using words from the conversation where possible, and avoid using any subjects.

Question: {question} Short answer:"""
            temperature = 0.7
        elif category == 3 and self.enable_category_aware_routing:
            user_prompt = build_concise_inference_prompt(context, question)
            temperature = 0.3
        elif category == 3:
            user_prompt = f"""Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

Question: {question} Short answer:"""
            temperature = 0.7
        elif category == 1 and routing_info["entity_state"].get("applied"):
            user_prompt = f"""Based on the retrieved conversation evidence, answer the state question about the named person.
Use first-person evidence from that person when possible.
Do not transfer another person's relationship, origin, or adoption status to the named person.
If multiple evidence snippets are needed, combine them into the shortest answer.
For relationship status, "single parent" or a breakup implies Single unless later evidence says otherwise.
For "where/from" questions, return only the place name.
For adoption status questions, return the current adoption state in a short phrase.

Evidence:
{context}

Question: {question}
Short answer:"""
            temperature = 0.3
        else:
            user_prompt = f"""Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

Question: {question} Short answer:"""
            temperature = 0.7

        normalization_info = {
            "enabled": self.enable_temporal_answer_normalization,
            "changed": False,
        }
        try:
            response = self.memory_system.llm_controller.llm.get_completion(
                user_prompt, temperature=temperature,
            )
            if self.enable_evidence_self_check and context.strip():
                check_prompt = f"""You are verifying a short answer against retrieved conversation evidence.

Question: {question}
Draft answer: {response}
Gold answer is not available to you.

Retrieved evidence:
{context}

If the draft answer is fully supported, repeat it exactly.
If it is unsupported or contradicted, output a corrected short answer using only the retrieved evidence.
Short answer:"""
                response = self.memory_system.llm_controller.llm.get_completion(
                    check_prompt, temperature=0.2,
                )
            if (
                self.enable_temporal_answer_normalization and
                category == 2 and
                context.strip()
            ):
                response, normalization_info = normalize_temporal_answer(
                    question, response, context
                )
        except Exception as e:
            logger.warning("answer_question failed: %s — returning empty", e)
            response = ""
        return (
            response,
            user_prompt,
            raw_context,
            retrieval_trace,
            normalization_info,
            routing_info,
        )


def setup_logger(log_file: Optional[str] = None) -> logging.Logger:
    """Set up logging configuration."""
    eval_logger = logging.getLogger('locomo_eval_robust')
    eval_logger.setLevel(logging.INFO)
    eval_logger.handlers.clear()
    eval_logger.propagate = False
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    eval_logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        eval_logger.addHandler(file_handler)

    return eval_logger


def infer_session_id(dia_id: str) -> Optional[int]:
    match = re.match(r"D(\d+):", str(dia_id))
    return int(match.group(1)) if match else None


def build_memory_sources(all_turns: List[tuple]) -> List[Dict[str, Optional[int]]]:
    sources = []
    for turn_index, (_, turn) in enumerate(all_turns):
        sources.append({
            "source_id": turn.dia_id,
            "session_id": infer_session_id(turn.dia_id),
            "turn_index": turn_index,
        })
    return sources


def extract_context_source_ids(raw_context: str) -> List[str]:
    return re.findall(r"source id:\s*([A-Za-z0-9:._-]+)", raw_context or "")


def token_overlap_score(answer: str, evidence_text: str) -> float:
    answer_tokens = set(text_tokens(answer))
    evidence_tokens = set(text_tokens(evidence_text))
    if not answer_tokens:
        return 0.0
    return len(answer_tokens & evidence_tokens) / len(answer_tokens)


def compute_retrieval_diagnostics(
    qa: QA,
    prediction: str,
    raw_context: str,
    retrieval_trace: List[Dict],
) -> Dict[str, float]:
    gold_evidence = set(qa.evidence or [])
    trace_source_ids = {
        item.get("source_id") for item in retrieval_trace if item.get("source_id")
    }
    context_source_ids = set(extract_context_source_ids(raw_context))
    retrieved_source_ids = trace_source_ids | context_source_ids

    if gold_evidence:
        evidence_hits = len(gold_evidence & retrieved_source_ids)
        supporting_recall = 1.0 if evidence_hits > 0 else 0.0
        evidence_coverage = evidence_hits / len(gold_evidence)
    else:
        supporting_recall = 0.0
        evidence_coverage = 0.0

    conflict_values = [
        float(item.get("conflict_penalty") or 0.0) for item in retrieval_trace
    ]
    conflict_hit_rate = 1.0 if any(value > 0.0 for value in conflict_values) else 0.0
    outdated_memory_usage_rate = (
        sum(1 for value in conflict_values if value >= 0.5) / len(conflict_values)
        if conflict_values else 0.0
    )
    temporal_consistency = (
        evidence_coverage if int(qa.category or 0) == 2 else max(evidence_coverage, supporting_recall)
    )
    answer_evidence_consistency = token_overlap_score(prediction, raw_context)

    return {
        "supporting_memory_recall_at_k": supporting_recall,
        "temporal_consistency": temporal_consistency,
        "conflict_hit_rate": conflict_hit_rate,
        "outdated_memory_usage_rate": outdated_memory_usage_rate,
        "evidence_coverage": evidence_coverage,
        "answer_evidence_consistency": answer_evidence_consistency,
    }


def aggregate_diagnostics(all_diagnostics: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not all_diagnostics:
        return {}

    grouped = defaultdict(list)
    for diagnostics in all_diagnostics:
        for metric_name, value in diagnostics.items():
            grouped[metric_name].append(float(value))

    return {
        metric_name: {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }
        for metric_name, values in grouped.items()
    }


def evaluate_dataset(dataset_path: str, model: str, output_path: Optional[str] = None,
                     ratio: float = 1.0, backend: str = "sglang",
                     temperature_c5: float = 0.5, retrieve_k: int = 10,
                     sglang_host: str = "http://localhost", sglang_port: int = 30000,
                     embedding_backend: str = "ollama",
                     embedding_model: str = "qwen3-embedding:8b",
                     ollama_host: str = "http://localhost",
                     ollama_port: int = 11434,
                     max_turns_per_sample: Optional[int] = None,
                     max_questions_per_sample: Optional[int] = None,
                     memory_log_interval: int = 10,
                     checkpoint_interval: int = 10,
                     memory_mode: str = "baseline",
                     temporal_conflict_config: Optional[TemporalConflictConfig] = None,
                     enable_evidence_self_check: bool = False,
                     enable_temporal_answer_normalization: bool = False,
                     enable_entity_state_routing: bool = False,
                     enable_category_aware_routing: bool = False,
                     entity_state_config: Optional[EntityStateRoutingConfig] = None,
                     category3_retrieve_k: Optional[int] = None):
    """Evaluate the robust agent on the LoComo dataset."""
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    model_slug = safe_filename(model)
    embedding_model_slug = safe_filename(embedding_model)
    log_filename = f"eval_robust_{model_slug}_{backend}_ratio{ratio}_{timestamp}.log"
    log_path = os.path.join(os.path.dirname(__file__), "logs", log_filename)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    eval_logger = setup_logger(log_path)
    eval_logger.info(f"Loading dataset from {dataset_path}")
    eval_logger.info(f"Using ROBUST memory layer (no JSON schema dependency)")
    eval_logger.info(
        f"Embedding backend: {embedding_backend}, embedding model: {embedding_model}"
    )
    eval_logger.info(f"Memory mode: {memory_mode}")
    if temporal_conflict_config:
        eval_logger.info(f"Temporal conflict config: {temporal_conflict_config.to_dict()}")
    if enable_evidence_self_check:
        eval_logger.info("Evidence self-check is enabled")
    if enable_temporal_answer_normalization:
        eval_logger.info("Temporal answer normalization is enabled")
    if enable_entity_state_routing:
        eval_logger.info(
            f"Entity-state routing is enabled: "
            f"{(entity_state_config or EntityStateRoutingConfig()).to_dict()}"
        )
    if enable_category_aware_routing:
        eval_logger.info(
            f"Category-aware routing is enabled; category3_retrieve_k={category3_retrieve_k}"
        )
    if max_turns_per_sample:
        eval_logger.info(f"Limiting memory creation to {max_turns_per_sample} turns per sample")
    if max_questions_per_sample:
        eval_logger.info(f"Limiting evaluation to {max_questions_per_sample} questions per sample")

    samples = load_locomo_dataset(dataset_path)
    eval_logger.info(f"Loaded {len(samples)} samples")

    if ratio < 1.0:
        num_samples = max(1, int(len(samples) * ratio))
        samples = samples[:num_samples]
        eval_logger.info(f"Using {num_samples} samples ({ratio*100:.1f}% of dataset)")

    results = []
    all_metrics = []
    all_categories = []
    all_diagnostics = []
    total_questions = 0
    category_counts = defaultdict(int)

    i = 0
    error_num = 0
    limit_slug = f"turns{max_turns_per_sample or 'all'}_qa{max_questions_per_sample or 'all'}"
    base_memories_dir = os.path.join(
        os.path.dirname(__file__),
        "cached_memories_robust_{}_{}_embed_{}_{}_{}".format(
            backend, model_slug, safe_filename(embedding_backend),
            embedding_model_slug, limit_slug
        ),
    )
    memories_dir = base_memories_dir
    if memory_mode != "baseline":
        memories_dir = base_memories_dir + "_mode_" + safe_filename(memory_mode)
    os.makedirs(memories_dir, exist_ok=True)
    allow_categories = [1, 2, 3, 4, 5]

    for sample_idx, sample in enumerate(samples):
        agent = RobustAdvancedMemAgent(model, backend, retrieve_k, temperature_c5,
                                       sglang_host, sglang_port,
                                       embedding_backend, embedding_model,
                                       ollama_host, ollama_port,
                                       memory_mode=memory_mode,
                                       temporal_conflict_config=temporal_conflict_config,
                                       enable_evidence_self_check=enable_evidence_self_check,
                                       enable_temporal_answer_normalization=enable_temporal_answer_normalization,
                                       enable_entity_state_routing=enable_entity_state_routing,
                                       enable_category_aware_routing=enable_category_aware_routing,
                                       entity_state_config=entity_state_config,
                                       category3_retrieve_k=category3_retrieve_k)

        memory_cache_file = os.path.join(memories_dir, f"memory_cache_sample_{sample_idx}.pkl")
        retriever_cache_file = os.path.join(memories_dir, f"retriever_cache_sample_{sample_idx}.pkl")
        retriever_cache_embeddings_file = os.path.join(
            memories_dir, f"retriever_cache_embeddings_sample_{sample_idx}.npy"
        )
        checkpoint_meta_file = os.path.join(memories_dir, f"memory_checkpoint_sample_{sample_idx}.json")
        baseline_memory_cache_file = os.path.join(base_memories_dir, f"memory_cache_sample_{sample_idx}.pkl")
        baseline_retriever_cache_file = os.path.join(base_memories_dir, f"retriever_cache_sample_{sample_idx}.pkl")
        baseline_retriever_cache_embeddings_file = os.path.join(
            base_memories_dir, f"retriever_cache_embeddings_sample_{sample_idx}.npy"
        )
        baseline_checkpoint_meta_file = os.path.join(
            base_memories_dir, f"memory_checkpoint_sample_{sample_idx}.json"
        )

        all_turns = []
        for _, turns in sample.conversation.sessions.items():
            for turn in turns.turns:
                all_turns.append((turns.date_time, turn))
        if max_turns_per_sample:
            all_turns = all_turns[:max_turns_per_sample]
        memory_sources = build_memory_sources(all_turns)
        total_turns_for_sample = len(all_turns)

        def save_memory_checkpoint(completed_turns: int, complete: bool):
            memories_to_cache = agent.memory_system.memories
            with open(memory_cache_file, 'wb') as f:
                pickle.dump(memories_to_cache, f)
            agent.memory_system.retriever.save(
                retriever_cache_file, retriever_cache_embeddings_file
            )
            checkpoint_meta = {
                "sample_idx": sample_idx,
                "completed_turns": completed_turns,
                "total_turns": total_turns_for_sample,
                "complete": complete,
                "model": model,
                "backend": backend,
                "embedding_backend": embedding_backend,
                "embedding_model": embedding_model,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }
            with open(checkpoint_meta_file, 'w') as f:
                json.dump(checkpoint_meta, f, indent=2)
            eval_logger.info(
                f"Saved memory checkpoint sample {sample_idx}: "
                f"{completed_turns}/{total_turns_for_sample} turns "
                f"({'complete' if complete else 'partial'})"
            )

        checkpoint_meta = None
        loaded_from_baseline_cache = False
        load_memory_cache_file = memory_cache_file
        load_retriever_cache_file = retriever_cache_file
        load_retriever_cache_embeddings_file = retriever_cache_embeddings_file
        load_checkpoint_meta_file = checkpoint_meta_file
        if (
            memory_mode != "baseline" and
            not os.path.exists(memory_cache_file) and
            os.path.exists(baseline_memory_cache_file)
        ):
            loaded_from_baseline_cache = True
            load_memory_cache_file = baseline_memory_cache_file
            load_retriever_cache_file = baseline_retriever_cache_file
            load_retriever_cache_embeddings_file = baseline_retriever_cache_embeddings_file
            load_checkpoint_meta_file = baseline_checkpoint_meta_file
            eval_logger.info(
                f"Temporal cache missing for sample {sample_idx}; "
                f"reusing baseline cache"
            )

        if os.path.exists(load_memory_cache_file):
            eval_logger.info(f"Loading cached memories for sample {sample_idx}")
            with open(load_memory_cache_file, 'rb') as f:
                cached_memories = pickle.load(f)
            agent.memory_system.memories = cached_memories
            agent.memory_system.enrich_existing_memories(memory_sources)
            if os.path.exists(load_retriever_cache_file):
                eval_logger.info(f"Found retriever cache files")
                agent.memory_system.retriever = agent.memory_system.retriever.load(
                    load_retriever_cache_file, load_retriever_cache_embeddings_file
                )
            else:
                eval_logger.info(f"No retriever cache found, loading from memory")
                agent.memory_system.load_retriever_from_memories(cached_memories)
            eval_logger.info(f"Successfully loaded {len(cached_memories)} memories")
            if os.path.exists(load_checkpoint_meta_file):
                with open(load_checkpoint_meta_file, 'r') as f:
                    checkpoint_meta = json.load(f)
            else:
                checkpoint_meta = {
                    "completed_turns": len(cached_memories),
                    "total_turns": len(cached_memories),
                    "complete": True,
                }
            if loaded_from_baseline_cache:
                save_memory_checkpoint(
                    int(checkpoint_meta.get("completed_turns", len(cached_memories))),
                    bool(checkpoint_meta.get("complete", True)),
                )

        completed_turns = 0
        memory_complete = False
        if checkpoint_meta:
            completed_turns = int(checkpoint_meta.get("completed_turns", len(agent.memory_system.memories)))
            memory_complete = bool(checkpoint_meta.get("complete", False))
            if checkpoint_meta.get("total_turns") != total_turns_for_sample:
                eval_logger.info(
                    f"Checkpoint total turns differs from current run "
                    f"({checkpoint_meta.get('total_turns')} vs {total_turns_for_sample}); "
                    f"continuing with current run limit"
                )

        if not memory_complete:
            if completed_turns > 0:
                eval_logger.info(
                    f"Resuming memory creation for sample {sample_idx}: "
                    f"{completed_turns}/{total_turns_for_sample} turns already complete"
                )
            else:
                eval_logger.info(f"No cached memories found for sample {sample_idx}. Creating new memories.")
            eval_logger.info(
                f"Creating memories for sample {sample_idx}: {total_turns_for_sample} turns"
            )

            for turn_number, (turn_datatime, turn) in enumerate(
                all_turns[completed_turns:], start=completed_turns + 1
            ):
                conversation_tmp = "Speaker " + turn.speaker + "says : " + turn.text
                if (
                    memory_log_interval > 0 and
                    (turn_number <= 3 or turn_number % memory_log_interval == 0)
                ):
                    eval_logger.info(
                        f"Memory start sample {sample_idx}: "
                        f"{turn_number}/{total_turns_for_sample} turns"
                    )
                source = memory_sources[turn_number - 1] if turn_number - 1 < len(memory_sources) else {}
                agent.add_memory(
                    conversation_tmp,
                    time=turn_datatime,
                    source_id=source.get("source_id"),
                    session_id=source.get("session_id"),
                    turn_index=source.get("turn_index"),
                )
                completed_turns = turn_number
                if (
                    memory_log_interval > 0 and
                    (completed_turns <= 3 or completed_turns % memory_log_interval == 0)
                ):
                    eval_logger.info(
                        f"Memory progress sample {sample_idx}: "
                        f"{completed_turns}/{total_turns_for_sample} turns"
                    )
                if (
                    checkpoint_interval > 0 and
                    completed_turns % checkpoint_interval == 0
                ):
                    save_memory_checkpoint(completed_turns, complete=False)

            save_memory_checkpoint(completed_turns, complete=True)
            eval_logger.info(f"Successfully cached {len(agent.memory_system.memories)} memories")

        eval_logger.info(f"Processing sample {sample_idx + 1}/{len(samples)}")

        questions_seen_for_sample = 0
        for qa in sample.qa:
            if int(qa.category) in allow_categories:
                if max_questions_per_sample and questions_seen_for_sample >= max_questions_per_sample:
                    break
                questions_seen_for_sample += 1
                total_questions += 1
                category_counts[qa.category] += 1

                (
                    prediction,
                    user_prompt,
                    raw_context,
                    retrieval_trace,
                    normalization_info,
                    routing_info,
                ) = agent.answer_question(
                    qa.question, qa.category, qa.final_answer
                )

                # Parse the prediction (handles both JSON and plain text)
                prediction = parse_plain_text_answer(prediction)

                eval_logger.info(f"Question {total_questions}: {qa.question}")
                eval_logger.info(f"Prediction: {safe_log_text(prediction)}")
                eval_logger.info(f"Reference: {safe_log_text(qa.final_answer)}")
                eval_logger.info(f"User Prompt: {safe_log_text(user_prompt)}")
                eval_logger.info(f"Category: {qa.category}")
                eval_logger.info(f"Raw Context: {safe_log_text(raw_context)}")

                metrics = calculate_metrics(prediction, qa.final_answer) if qa.final_answer else {
                    "exact_match": 0, "f1": 0.0, "rouge1_f": 0.0, "rouge2_f": 0.0,
                    "rougeL_f": 0.0, "bleu1": 0.0, "bleu2": 0.0, "bleu3": 0.0,
                    "bleu4": 0.0, "bert_f1": 0.0, "meteor": 0.0, "sbert_similarity": 0.0
                }

                all_metrics.append(metrics)
                all_categories.append(qa.category)
                diagnostics = compute_retrieval_diagnostics(
                    qa, prediction, raw_context, retrieval_trace
                )
                all_diagnostics.append(diagnostics)

                result = {
                    "sample_id": sample_idx,
                    "question": qa.question,
                    "prediction": prediction,
                    "reference": qa.final_answer,
                    "category": qa.category,
                    "evidence": qa.evidence,
                    "metrics": metrics,
                    "diagnostics": diagnostics,
                    "temporal_answer_normalization": normalization_info,
                    "routing": routing_info,
                    "retrieval_trace": retrieval_trace,
                    "raw_context": raw_context,
                }
                results.append(result)

                if total_questions % 10 == 0:
                    eval_logger.info(f"Processed {total_questions} questions")

    aggregate_results = aggregate_metrics(all_metrics, all_categories)
    aggregate_diagnostic_results = aggregate_diagnostics(all_diagnostics)

    final_results = {
        "model": model,
        "dataset": dataset_path,
        "memory_layer": "robust",
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "ollama_base_url": f"{ollama_host}:{ollama_port}",
        "memory_mode": memory_mode,
        "temporal_conflict_config": (
            temporal_conflict_config.to_dict() if temporal_conflict_config else None
        ),
        "enable_evidence_self_check": enable_evidence_self_check,
        "enable_temporal_answer_normalization": enable_temporal_answer_normalization,
        "enable_entity_state_routing": enable_entity_state_routing,
        "enable_category_aware_routing": enable_category_aware_routing,
        "entity_state_config": entity_state_config.to_dict() if entity_state_config else None,
        "category3_retrieve_k": category3_retrieve_k,
        "max_turns_per_sample": max_turns_per_sample,
        "max_questions_per_sample": max_questions_per_sample,
        "total_questions": total_questions,
        "category_distribution": {
            str(cat): count for cat, count in category_counts.items()
        },
        "aggregate_metrics": aggregate_results,
        "aggregate_diagnostics": aggregate_diagnostic_results,
        "individual_results": results,
    }
    eval_logger.info(f"Error number: {error_num}")

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(final_results, f, indent=2)
        eval_logger.info(f"Results saved to {output_path}")

    eval_logger.info("Evaluation Summary:")
    eval_logger.info(f"Total questions evaluated: {total_questions}")
    eval_logger.info("Category Distribution:")
    for category, count in sorted(category_counts.items()):
        eval_logger.info(f"Category {category}: {count} questions ({count/total_questions*100:.1f}%)")

    eval_logger.info("Aggregate Metrics:")
    for split_name, metrics in aggregate_results.items():
        eval_logger.info(f"{split_name.replace('_', ' ').title()}:")
        for metric_name, stats in metrics.items():
            eval_logger.info(f"  {metric_name}:")
            for stat_name, value in stats.items():
                eval_logger.info(f"    {stat_name}: {value:.4f}")

    return final_results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate robust text-only agent on LoComo dataset (no JSON schema dependency)"
    )
    parser.add_argument("--dataset", type=str, default="data/locomo10.json",
                        help="Path to the dataset file")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="Model to use")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save evaluation results")
    parser.add_argument("--ratio", type=float, default=1.0,
                        help="Ratio of dataset to evaluate (0.0 to 1.0)")
    parser.add_argument("--backend", type=str, default="openai",
                        help="Backend to use (openai, ollama, sglang, or vllm)")
    parser.add_argument("--temperature_c5", type=float, default=0.5,
                        help="Temperature for category 5 questions")
    parser.add_argument("--retrieve_k", type=int, default=10,
                        help="Number of memories to retrieve")
    parser.add_argument("--sglang_host", type=str, default="http://localhost",
                        help="SGLang server host (for sglang backend)")
    parser.add_argument("--sglang_port", type=int, default=30000,
                        help="SGLang server port (for sglang backend)")
    parser.add_argument("--embedding_backend", type=str, default="ollama",
                        help="Embedding backend to use (ollama or sentence-transformers)")
    parser.add_argument("--embedding_model", type=str, default="qwen3-embedding:8b",
                        help="Embedding model to use")
    parser.add_argument("--ollama_host", type=str, default="http://localhost",
                        help="Ollama host")
    parser.add_argument("--ollama_port", type=int, default=11434,
                        help="Ollama port")
    parser.add_argument("--max_turns_per_sample", type=int, default=None,
                        help="Optional smoke-test limit for memory turns per sample")
    parser.add_argument("--max_questions_per_sample", type=int, default=None,
                        help="Optional smoke-test limit for questions per sample")
    parser.add_argument("--memory_log_interval", type=int, default=10,
                        help="Log memory creation progress every N turns; 0 disables progress logs")
    parser.add_argument("--checkpoint_interval", type=int, default=10,
                        help="Save resumable memory checkpoint every N turns; 0 disables interval checkpoints")
    parser.add_argument("--memory_mode", type=str, default="baseline",
                        choices=["baseline", "temporal_conflict"],
                        help="Memory retrieval mode")
    parser.add_argument("--enable_evidence_self_check", action="store_true",
                        help="Run an extra answer-time evidence consistency check")
    parser.add_argument("--enable_temporal_answer_normalization", action="store_true",
                        help="Normalize relative category-2 answers using retrieved evidence timestamps")
    parser.add_argument("--enable_entity_state_routing", action="store_true",
                        help="Complete evidence for category-1 entity-state questions")
    parser.add_argument("--enable_category_aware_routing", action="store_true",
                        help="Use category-aware retrieval/prompt policy, especially semantic-only C3 routing")
    parser.add_argument("--entity_state_max_extra", type=int, default=4,
                        help="Maximum extra evidence snippets for entity-state completion")
    parser.add_argument("--entity_state_min_score", type=float, default=2.0,
                        help="Minimum heuristic score for entity-state evidence completion")
    parser.add_argument("--category3_retrieve_k", type=int, default=None,
                        help="Optional retrieval k for category-3 semantic-only routing")
    parser.add_argument("--tc_alpha", type=float, default=1.0,
                        help="Temporal-conflict rerank weight for semantic similarity")
    parser.add_argument("--tc_beta", type=float, default=0.25,
                        help="Temporal-conflict rerank weight for temporal relevance")
    parser.add_argument("--tc_gamma", type=float, default=0.15,
                        help="Temporal-conflict rerank weight for A-MEM link score")
    parser.add_argument("--tc_delta", type=float, default=0.35,
                        help="Temporal-conflict rerank weight for conflict penalty")
    parser.add_argument("--tc_candidate_multiplier", type=int, default=3,
                        help="Retrieve k*N candidates before temporal-conflict reranking")
    parser.add_argument("--tc_min_candidate_pool", type=int, default=20,
                        help="Minimum candidate pool size before temporal-conflict reranking")
    parser.add_argument("--tc_conflict_overlap_threshold", type=float, default=0.30,
                        help="Token-overlap threshold for heuristic conflict candidate detection")
    parser.add_argument("--tc_disable_temporal", action="store_true",
                        help="Ablation: remove temporal relevance from rerank")
    parser.add_argument("--tc_disable_conflict", action="store_true",
                        help="Ablation: remove conflict penalty from rerank")
    parser.add_argument("--tc_disable_link", action="store_true",
                        help="Ablation: remove A-MEM link score from rerank")
    parser.add_argument("--tc_latest_only", action="store_true",
                        help="Ablation baseline: heavily penalize candidates with later conflict candidates")
    args = parser.parse_args()

    if args.ratio <= 0.0 or args.ratio > 1.0:
        raise ValueError("Ratio must be between 0.0 and 1.0")

    dataset_path = os.path.join(os.path.dirname(__file__), args.dataset)
    output_path = safe_output_path(os.path.dirname(__file__), args.output)
    temporal_conflict_config = TemporalConflictConfig(
        alpha=args.tc_alpha,
        beta=args.tc_beta,
        gamma=args.tc_gamma,
        delta=args.tc_delta,
        candidate_multiplier=args.tc_candidate_multiplier,
        min_candidate_pool=args.tc_min_candidate_pool,
        conflict_overlap_threshold=args.tc_conflict_overlap_threshold,
        disable_temporal=args.tc_disable_temporal,
        disable_conflict=args.tc_disable_conflict,
        disable_link=args.tc_disable_link,
        latest_only=args.tc_latest_only,
    )
    entity_state_config = EntityStateRoutingConfig(
        max_extra_evidence=args.entity_state_max_extra,
        min_score=args.entity_state_min_score,
    )

    evaluate_dataset(
        dataset_path, args.model, output_path, args.ratio,
        args.backend, args.temperature_c5, args.retrieve_k,
        args.sglang_host, args.sglang_port,
        args.embedding_backend, args.embedding_model,
        args.ollama_host, args.ollama_port,
        args.max_turns_per_sample, args.max_questions_per_sample,
        args.memory_log_interval, args.checkpoint_interval,
        args.memory_mode, temporal_conflict_config,
        args.enable_evidence_self_check,
        args.enable_temporal_answer_normalization,
        args.enable_entity_state_routing,
        args.enable_category_aware_routing,
        entity_state_config,
        args.category3_retrieve_k,
    )


if __name__ == "__main__":
    main()
