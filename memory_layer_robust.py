"""
Robust A-MEM memory layer — drop-in replacement for memory_layer.py.

Key differences from the original:
  - No response_format / JSON schema dependency in LLM calls
  - Plain-text prompts with section-marker parsing (via llm_text_parsers)
  - Structured logging instead of print()
  - Retry wrapper for transient LLM failures
  - Connectivity check on controller init
  - Graceful degradation: evolution failure -> memory stored without evolution
"""

from typing import List, Dict, Optional, Literal, Any
import json
import re
import uuid
import os
import pickle
import time
import logging
import functools
from datetime import datetime
from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from memory_layer import SimpleEmbeddingRetriever, simple_tokenize
from llm_text_parsers import (
    ANALYZE_CONTENT_PROMPT,
    EVOLUTION_DECISION_PROMPT,
    STRENGTHEN_DETAILS_PROMPT,
    UPDATE_NEIGHBORS_PROMPT,
    FOCUSED_KEYWORDS_PROMPT,
    parse_analyze_content,
    parse_evolution_decision,
    parse_strengthen_details,
    parse_update_neighbors,
    validate_analysis_result,
)
from temporal_conflict import (
    TemporalConflictConfig,
    enrich_memory,
    ensure_temporal_metadata,
    rerank_memories,
)

logger = logging.getLogger("amem_robust")

# ---------------------------------------------------------------------------
# Retry decorator
# ---------------------------------------------------------------------------

def retry_llm_call(max_retries: int = 2, base_delay: float = 1.0):
    """Decorator: retry an LLM call with exponential backoff."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exc = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            "LLM call %s failed (attempt %d/%d): %s — retrying in %.1fs",
                            func.__name__, attempt + 1, max_retries + 1, e, delay,
                        )
                        time.sleep(delay)
            logger.error("LLM call %s failed after %d attempts: %s",
                         func.__name__, max_retries + 1, last_exc)
            raise last_exc
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Robust LLM Controllers — no response_format parameter
# ---------------------------------------------------------------------------

class RobustBaseLLMController(ABC):
    """Base class for robust LLM controllers (no JSON schema dependency)."""

    SYSTEM_MESSAGE = "Follow the format specified in the prompt exactly. Do not add extra commentary."

    @abstractmethod
    def get_completion(self, prompt: str, temperature: float = 0.7) -> str:
        """Get a plain-text completion from the LLM."""
        pass

    def check_connectivity(self):
        """Send a test call to verify the backend is reachable."""
        try:
            response = self.get_completion("Reply with exactly one word: READY", temperature=0.0)
            if not response or not response.strip():
                raise ConnectionError("Empty response from LLM backend")
            logger.info("LLM connectivity check passed (response: %s)", response.strip()[:50])
        except Exception as e:
            raise ConnectionError(
                f"Cannot reach LLM backend: {e}. "
                "Check that the server is running and accessible."
            ) from e


class RobustOpenAIController(RobustBaseLLMController):
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("OpenAI package not found. Install it with: pip install openai")
        self.model = model
        if api_key is None:
            api_key = os.getenv('OPENAI_API_KEY')
        if api_key is None:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        self.client = OpenAI(api_key=api_key)

    @retry_llm_call(max_retries=2)
    def get_completion(self, prompt: str, temperature: float = 0.7) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_MESSAGE},
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=1000,
        )
        return response.choices[0].message.content


class RobustOllamaController(RobustBaseLLMController):
    """Direct Ollama library controller (no LiteLLM proxy)."""

    def __init__(self, model: str = "llama2",
                 host: str = "http://localhost",
                 port: int = 11434):
        import requests as _requests
        self._requests = _requests
        self.model = model
        self.base_url = os.getenv("OLLAMA_HOST", f"{host}:{port}")

    @retry_llm_call(max_retries=2)
    def get_completion(self, prompt: str, temperature: float = 0.7) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_MESSAGE},
                {"role": "user", "content": prompt}
            ],
            "options": {
                "temperature": temperature,
                "num_predict": 1000,
            },
            "stream": False,
            "think": False,
        }
        response = self._requests.post(
            f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=300,
        )
        if response.status_code == 200:
            message = response.json()["message"]
            content = message.get("content") or ""
            if content.strip():
                return content
            thinking = message.get("thinking") or ""
            if thinking.strip():
                match = re.search(r"(?:Answer|Short answer)\s*:\s*(.+)", thinking, re.IGNORECASE | re.DOTALL)
                if match:
                    return match.group(1).strip().splitlines()[0].strip()
            return content
        raise RuntimeError(f"Ollama server returned status {response.status_code}: {response.text}")


class RobustSGLangController(RobustBaseLLMController):
    def __init__(self, model: str = "llama2",
                 sglang_host: str = "http://localhost",
                 sglang_port: int = 30000):
        import requests as _requests
        self._requests = _requests
        self.model = model
        self.base_url = f"{sglang_host}:{sglang_port}"

    @retry_llm_call(max_retries=2)
    def get_completion(self, prompt: str, temperature: float = 0.7) -> str:
        payload = {
            "text": prompt,
            "sampling_params": {
                "temperature": temperature,
                "max_new_tokens": 1000,
            }
        }
        response = self._requests.post(
            f"{self.base_url}/generate",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
        if response.status_code == 200:
            return response.json().get("text", "")
        raise RuntimeError(f"SGLang server returned status {response.status_code}: {response.text}")


class RobustVLLMController(RobustBaseLLMController):
    """Controller for vLLM's OpenAI-compatible API server."""

    def __init__(self, model: str = "llama2",
                 vllm_host: str = "http://localhost",
                 vllm_port: int = 30000):
        import requests as _requests
        self._requests = _requests
        self.model = model
        self.base_url = f"{vllm_host}:{vllm_port}"

    @retry_llm_call(max_retries=2)
    def get_completion(self, prompt: str, temperature: float = 0.7) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_MESSAGE},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": 1000,
        }
        response = self._requests.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=120,
        )
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        raise RuntimeError(f"vLLM server returned status {response.status_code}: {response.text}")


class RobustLiteLLMController(RobustBaseLLMController):
    """LiteLLM controller for universal LLM access (Ollama, SGLang, etc.)."""

    def __init__(self, model: str, api_base: Optional[str] = None,
                 api_key: Optional[str] = None):
        from litellm import completion as _completion
        self._completion = _completion
        self.model = model
        self.api_base = api_base
        self.api_key = api_key or "EMPTY"

    @retry_llm_call(max_retries=2)
    def get_completion(self, prompt: str, temperature: float = 0.7) -> str:
        completion_args = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.SYSTEM_MESSAGE},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
        }
        if self.api_base:
            completion_args["api_base"] = self.api_base
        if self.api_key:
            completion_args["api_key"] = self.api_key

        response = self._completion(**completion_args)
        return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class RobustLLMController:
    """Factory that selects the right robust LLM controller."""

    def __init__(self,
                 backend: Literal["openai", "ollama", "sglang", "vllm"] = "sglang",
                 model: str = "gpt-4",
                 api_key: Optional[str] = None,
                 api_base: Optional[str] = None,
                 sglang_host: str = "http://localhost",
                 sglang_port: int = 30000,
                 ollama_host: str = "http://localhost",
                 ollama_port: int = 11434,
                 check_connection: bool = False):
        if backend == "openai":
            self.llm = RobustOpenAIController(model, api_key)
        elif backend == "ollama":
            self.llm = RobustOllamaController(model, ollama_host, ollama_port)
        elif backend == "sglang":
            self.llm = RobustSGLangController(model, sglang_host, sglang_port)
        elif backend == "vllm":
            self.llm = RobustVLLMController(model, sglang_host, sglang_port)
        else:
            raise ValueError("Backend must be 'openai', 'ollama', 'sglang', or 'vllm'")

        if check_connection:
            self.llm.check_connectivity()


# ---------------------------------------------------------------------------
# Embedding retrievers
# ---------------------------------------------------------------------------

class _RetrieverModelConfig:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def get_config_dict(self) -> Dict[str, str]:
        return {"model_name": self.model_name}


class OllamaEmbeddingRetriever:
    """Embedding retriever backed by Ollama's /api/embed endpoint."""

    def __init__(self, model_name: str = "qwen3-embedding:8b",
                 host: str = "http://localhost", port: int = 11434):
        self.model_name = model_name
        self.base_url = os.getenv("OLLAMA_HOST", f"{host}:{port}")
        self.model = _RetrieverModelConfig(model_name)
        self.corpus = []
        self.embeddings = None
        self.document_ids = {}

    def _embed(self, documents: List[str]) -> np.ndarray:
        import requests

        if not documents:
            return np.empty((0, 0), dtype=np.float32)

        def request_embeddings(texts: List[str]):
            return requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model_name, "input": texts},
                timeout=300,
            )

        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model_name, "input": documents},
            timeout=300,
        )
        if response.status_code != 200 and len(documents) > 1:
            return np.vstack([self._embed([doc]) for doc in documents])
        if response.status_code != 200:
            cleaned = self._clean_embedding_text(documents[0])
            if cleaned != documents[0]:
                response = request_embeddings([cleaned])
        if response.status_code != 200:
            fallback_tokens = re.findall(r"[A-Za-z0-9]+", str(documents[0]).lower())
            fallback = " ".join(fallback_tokens[:128]) or "empty"
            response = request_embeddings([fallback])
        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama embedding server returned {response.status_code}: {response.text}"
            )
        embeddings = response.json().get("embeddings")
        if not embeddings:
            raise RuntimeError("Ollama embedding server returned no embeddings")
        return np.nan_to_num(
            np.asarray(embeddings, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    @staticmethod
    def _clean_embedding_text(text: str) -> str:
        text = str(text)
        text = text.replace("’", "'").replace("`", "'")
        text = re.sub(r"\b([A-Za-z]+)'s\b", r"\1 is", text)
        text = re.sub(r"\b([A-Za-z]+)'re\b", r"\1 are", text)
        text = re.sub(r"\b([A-Za-z]+)'ve\b", r"\1 have", text)
        text = re.sub(r"\b([A-Za-z]+)'ll\b", r"\1 will", text)
        text = re.sub(r"\b([A-Za-z]+)'d\b", r"\1 would", text)
        text = re.sub(r"\b([A-Za-z]+)n't\b", r"\1 not", text)
        text = text.replace("'", "")
        text = re.sub(r"\s+", " ", text).strip()
        return text[:2000]

    def add_documents(self, documents: List[str]):
        if not documents:
            return

        new_embeddings = self._embed(documents)
        if not self.corpus:
            self.corpus = list(documents)
            self.embeddings = new_embeddings
            self.document_ids = {doc: idx for idx, doc in enumerate(documents)}
            return

        start_idx = len(self.corpus)
        self.corpus.extend(documents)
        self.embeddings = (
            new_embeddings if self.embeddings is None
            else np.vstack([self.embeddings, new_embeddings])
        )
        for idx, doc in enumerate(documents):
            self.document_ids[doc] = start_idx + idx

    def search(self, query: str, k: int = 5) -> List[int]:
        return [idx for idx, _ in self.search_with_scores(query, k)]

    def search_with_scores(self, query: str, k: int = 5) -> List[tuple]:
        if not self.corpus or self.embeddings is None:
            return []

        query_embedding = self._embed([query])[0]
        similarities = cosine_similarity([query_embedding], self.embeddings)[0]
        top_k_indices = np.argsort(similarities)[-min(k, len(self.corpus)):][::-1]
        return [(int(idx), float(similarities[idx])) for idx in top_k_indices.tolist()]

    def save(self, retriever_cache_file: str, retriever_cache_embeddings_file: str):
        if self.embeddings is not None:
            np.save(retriever_cache_embeddings_file, self.embeddings)

        state = {
            "corpus": self.corpus,
            "document_ids": self.document_ids,
            "model_name": self.model_name,
            "base_url": self.base_url,
            "embedding_backend": "ollama",
        }
        with open(retriever_cache_file, "wb") as f:
            pickle.dump(state, f)

    def load(self, retriever_cache_file: str, retriever_cache_embeddings_file: str):
        if os.path.exists(retriever_cache_embeddings_file):
            self.embeddings = np.load(retriever_cache_embeddings_file)

        if os.path.exists(retriever_cache_file):
            with open(retriever_cache_file, "rb") as f:
                state = pickle.load(f)
            self.corpus = state["corpus"]
            self.document_ids = state["document_ids"]
            self.model_name = state.get("model_name", self.model_name)
            self.base_url = os.getenv("OLLAMA_HOST", state.get("base_url", self.base_url))
            self.model = _RetrieverModelConfig(self.model_name)
        return self

    @classmethod
    def load_from_local_memory(cls, memories: Dict, model_name: str,
                               host: str = "http://localhost",
                               port: int = 11434) -> "OllamaEmbeddingRetriever":
        all_docs = []
        for m in memories.values():
            metadata_text = f"{m.context} {' '.join(m.keywords)} {' '.join(m.tags)}"
            all_docs.append(f"{m.content} , {metadata_text}")

        retriever = cls(model_name, host, port)
        retriever.add_documents(all_docs)
        return retriever


def create_retriever(embedding_backend: str, model_name: str,
                     ollama_host: str = "http://localhost",
                     ollama_port: int = 11434):
    if embedding_backend == "ollama":
        return OllamaEmbeddingRetriever(model_name, ollama_host, ollama_port)
    if embedding_backend in ("sentence-transformers", "sentence_transformers"):
        return SimpleEmbeddingRetriever(model_name)
    raise ValueError("embedding_backend must be 'ollama' or 'sentence-transformers'")


# ---------------------------------------------------------------------------
# RobustMemoryNote
# ---------------------------------------------------------------------------

class RobustMemoryNote:
    """Memory note that uses plain-text LLM calls for metadata extraction."""

    def __init__(self,
                 content: str,
                 id: Optional[str] = None,
                 keywords: Optional[List[str]] = None,
                 links: Optional[Dict] = None,
                 importance_score: Optional[float] = None,
                 retrieval_count: Optional[int] = None,
                 timestamp: Optional[str] = None,
                 last_accessed: Optional[str] = None,
                 context: Optional[str] = None,
                 evolution_history: Optional[List] = None,
                 category: Optional[str] = None,
                 tags: Optional[List[str]] = None,
                 source_id: Optional[str] = None,
                 session_id: Optional[int] = None,
                 turn_index: Optional[int] = None,
                 temporal_metadata: Optional[Dict[str, Any]] = None,
                 invalidated_by: Optional[List[int]] = None,
                 conflict_group: Optional[str] = None,
                 llm_controller: Optional[RobustLLMController] = None):

        self.content = content

        if llm_controller and any(p is None for p in [keywords, context, category, tags]):
            analysis = self.analyze_content(content, llm_controller)
            logger.debug("analysis result: %s", analysis)
            keywords = keywords or analysis["keywords"]
            context = context or analysis["context"]
            tags = tags or analysis["tags"]

        self.id = id or str(uuid.uuid4())
        self.keywords = keywords or []
        self.links = links or []
        self.importance_score = importance_score or 1.0
        self.retrieval_count = retrieval_count or 0
        current_time = datetime.now().strftime("%Y%m%d%H%M")
        self.timestamp = timestamp or current_time
        self.last_accessed = last_accessed or current_time

        self.context = context or "General"
        if isinstance(self.context, list):
            self.context = " ".join(self.context)

        self.evolution_history = evolution_history or []
        self.category = category or "Uncategorized"
        self.tags = tags or []
        self.source_id = source_id
        self.session_id = session_id
        self.turn_index = turn_index
        self.temporal_metadata = temporal_metadata or {}
        self.invalidated_by = invalidated_by or []
        self.conflict_group = conflict_group

    @staticmethod
    def analyze_content(content: str, llm_controller: RobustLLMController) -> Dict:
        """Analyze content using plain-text prompt + section-marker parsing."""
        prompt = ANALYZE_CONTENT_PROMPT.format(content=content)
        try:
            response = llm_controller.llm.get_completion(prompt)
            analysis = parse_analyze_content(response, content)

            # If keywords still empty after parsing, try focused retry
            if not analysis["keywords"]:
                logger.info("Keywords empty after initial parse — retrying with focused prompt")
                retry_prompt = FOCUSED_KEYWORDS_PROMPT.format(content=content)
                retry_response = llm_controller.llm.get_completion(retry_prompt, temperature=0.3)
                from llm_text_parsers import _parse_list_items
                analysis["keywords"] = _parse_list_items(retry_response)

            # Final validation
            analysis = validate_analysis_result(analysis, content)
            return analysis

        except Exception as e:
            logger.error("Error analyzing content: %s", e)
            # Graceful degradation: heuristic keywords/context
            from llm_text_parsers import _heuristic_keywords, _heuristic_context
            return {
                "keywords": _heuristic_keywords(content),
                "context": _heuristic_context(content),
                "tags": _heuristic_keywords(content, 3),
            }


# ---------------------------------------------------------------------------
# RobustAgenticMemorySystem
# ---------------------------------------------------------------------------

class RobustAgenticMemorySystem:
    """Memory management system using plain-text LLM calls (no JSON schema)."""

    def __init__(self,
                 model_name: str = 'all-MiniLM-L6-v2',
                 llm_backend: str = "sglang",
                 llm_model: str = "gpt-4o-mini",
                 evo_threshold: int = 100,
                 api_key: Optional[str] = None,
                 api_base: Optional[str] = None,
                 sglang_host: str = "http://localhost",
                 sglang_port: int = 30000,
                 embedding_backend: str = "sentence-transformers",
                 ollama_host: str = "http://localhost",
                 ollama_port: int = 11434,
                 check_connection: bool = False,
                 memory_mode: str = "baseline",
                 temporal_conflict_config: Optional[TemporalConflictConfig] = None):

        self.memories: Dict[str, RobustMemoryNote] = {}
        self.embedding_backend = embedding_backend
        self.embedding_model = model_name
        self.ollama_host = ollama_host
        self.ollama_port = ollama_port
        self.retriever = create_retriever(
            embedding_backend, model_name, ollama_host, ollama_port
        )
        self.llm_controller = RobustLLMController(
            llm_backend, llm_model, api_key, api_base,
            sglang_host, sglang_port, ollama_host, ollama_port, check_connection,
        )
        self.evo_cnt = 0
        self.evo_threshold = evo_threshold
        self.memory_mode = memory_mode
        self.temporal_conflict_config = temporal_conflict_config or TemporalConflictConfig()
        self.last_retrieval_trace: List[Dict[str, Any]] = []

    # ---- public API (mirrors AgenticMemorySystem) ----

    def add_note(self, content: str, time: str = None, **kwargs) -> str:
        """Add a new memory note."""
        note = RobustMemoryNote(
            content=content,
            llm_controller=self.llm_controller,
            timestamp=time,
            **kwargs,
        )
        evo_label, note = self.process_memory(note)
        enrich_memory(note, sequence_id=len(self.memories))
        self.memories[note.id] = note
        self.retriever.add_documents([
            "content:" + note.content +
            " context:" + note.context +
            " keywords: " + ", ".join(note.keywords) +
            " tags: " + ", ".join(note.tags)
        ])
        if evo_label:
            self.evo_cnt += 1
            if self.evo_cnt % self.evo_threshold == 0:
                self.consolidate_memories()
        return note.id

    def consolidate_memories(self):
        """Re-initialize the retriever with current memory state."""
        try:
            model_name = self.retriever.model.get_config_dict()['model_name']
        except (AttributeError, KeyError):
            model_name = self.embedding_model

        self.retriever = create_retriever(
            self.embedding_backend, model_name, self.ollama_host, self.ollama_port
        )
        for memory in self.memories.values():
            metadata_text = f"{memory.context} {' '.join(memory.keywords)} {' '.join(memory.tags)}"
            self.retriever.add_documents([memory.content + " , " + metadata_text])

    def load_retriever_from_memories(self, memories: Dict):
        """Rebuild the retriever from cached memories using the configured backend."""
        if self.embedding_backend == "ollama":
            self.retriever = OllamaEmbeddingRetriever.load_from_local_memory(
                memories, self.embedding_model, self.ollama_host, self.ollama_port
            )
        else:
            self.retriever = SimpleEmbeddingRetriever.load_from_local_memory(
                memories, self.embedding_model
            )
        return self.retriever

    def enrich_existing_memories(self, memory_sources: Optional[List[Dict[str, Any]]] = None):
        """Backfill temporal/provenance metadata for cached memories."""
        for idx, memory in enumerate(self.memories.values()):
            source = memory_sources[idx] if memory_sources and idx < len(memory_sources) else {}
            enrich_memory(
                memory,
                sequence_id=idx,
                source_id=source.get("source_id"),
                session_id=source.get("session_id"),
                turn_index=source.get("turn_index"),
            )

    def _search_with_scores(self, query: str, k: int) -> List[tuple]:
        """Return (memory_index, similarity) pairs for supported retrievers."""
        if hasattr(self.retriever, "search_with_scores"):
            return self.retriever.search_with_scores(query, k)

        if not getattr(self.retriever, "corpus", None):
            return []

        try:
            embeddings = getattr(self.retriever, "embeddings", None)
            if embeddings is None:
                raise ValueError("retriever has no embeddings")
            query_embedding = self.retriever.model.encode([query])[0]
            similarities = cosine_similarity([query_embedding], embeddings)[0]
            top_k_indices = np.argsort(similarities)[-min(k, len(self.retriever.corpus)):][::-1]
            return [(int(idx), float(similarities[idx])) for idx in top_k_indices.tolist()]
        except Exception as e:
            logger.debug("Falling back to rank-only search scores: %s", e)
            indices = self.retriever.search(query, k)
            denom = max(1, len(indices) - 1)
            return [
                (int(idx), float(1.0 - (rank / denom if denom else 0.0)))
                for rank, idx in enumerate(indices)
            ]

    def _rank_memory_indices(self, query: str, k: int = 5,
                             original_query: Optional[str] = None,
                             category: Optional[int] = None,
                             use_temporal: bool = True) -> List[int]:
        if not self.memories:
            self.last_retrieval_trace = []
            return []

        all_memories = list(self.memories.values())
        for idx, memory in enumerate(all_memories):
            ensure_temporal_metadata(memory, idx)

        if self.memory_mode != "temporal_conflict" or not use_temporal:
            scored = self._search_with_scores(query, k)
            self.last_retrieval_trace = [
                {
                    "memory_index": idx,
                    "semantic_rank": rank,
                    "semantic_similarity": score,
                    "semantic_score": score,
                    "temporal_relevance": 0.0,
                    "link_score": 0.0,
                    "conflict_penalty": 0.0,
                    "conflict_with_later_indices": [],
                    "conflict_terms": [],
                    "final_score": score,
                    "source_id": getattr(all_memories[idx], "source_id", None),
                    "timestamp": getattr(all_memories[idx], "timestamp", None),
                }
                for rank, (idx, score) in enumerate(scored, start=1)
                if 0 <= idx < len(all_memories)
            ]
            return [idx for idx, _ in scored]

        pool_k = max(
            k,
            self.temporal_conflict_config.min_candidate_pool,
            k * max(1, self.temporal_conflict_config.candidate_multiplier),
        )
        scored = self._search_with_scores(query, min(pool_k, len(all_memories)))
        reranked = rerank_memories(
            query=query,
            scored_indices=scored,
            all_memories=all_memories,
            k=k,
            config=self.temporal_conflict_config,
            original_query=original_query,
            category=category,
        )
        self.last_retrieval_trace = reranked
        return [item["memory_index"] for item in reranked]

    def _memory_to_text(self, memory: RobustMemoryNote, index: int,
                        trace: Optional[Dict[str, Any]] = None,
                        include_scores: bool = False) -> str:
        score_text = ""
        if include_scores and trace:
            score_text = (
                "\t retrieval score: " + f"{trace.get('final_score', 0.0):.4f}" +
                "\t temporal relevance: " + f"{trace.get('temporal_relevance', 0.0):.4f}" +
                "\t conflict penalty: " + f"{trace.get('conflict_penalty', 0.0):.4f}"
            )
        source_text = ""
        source_id = getattr(memory, "source_id", None)
        if source_id:
            source_text = "\t source id: " + str(source_id)
        return (
            "memory index:" + str(index) +
            source_text +
            "\t talk start time:" + str(memory.timestamp) +
            "\t memory content: " + str(memory.content) +
            "\t memory context: " + str(memory.context) +
            "\t memory keywords: " + str(memory.keywords) +
            "\t memory tags: " + str(memory.tags) +
            score_text + "\n"
        )

    def find_related_memories(self, query: str, k: int = 5,
                              original_query: Optional[str] = None,
                              category: Optional[int] = None,
                              use_temporal: bool = True) -> tuple:
        """Find related memories using embedding retrieval."""
        if not self.memories:
            return "", []

        indices = self._rank_memory_indices(query, k, original_query, category, use_temporal)
        all_memories = list(self.memories.values())
        memory_str = ""
        trace_by_index = {
            item["memory_index"]: item for item in self.last_retrieval_trace
        }
        for i in indices:
            memory_str += self._memory_to_text(
                all_memories[i], i, trace_by_index.get(i),
                include_scores=self.memory_mode == "temporal_conflict" and use_temporal,
            )
        return memory_str, indices

    def find_related_memories_raw(self, query: str, k: int = 5,
                                  original_query: Optional[str] = None,
                                  category: Optional[int] = None,
                                  use_temporal: bool = True) -> str:
        """Find related memories with neighborhood expansion."""
        if not self.memories:
            return ""

        indices = self._rank_memory_indices(query, k, original_query, category, use_temporal)
        all_memories = list(self.memories.values())
        memory_str = ""
        trace_by_index = {
            item["memory_index"]: item for item in self.last_retrieval_trace
        }
        for i in indices:
            j = 0
            memory_str += self._memory_to_text(
                all_memories[i], i, trace_by_index.get(i),
                include_scores=self.memory_mode == "temporal_conflict" and use_temporal,
            )
            neighborhood = all_memories[i].links
            for neighbor in neighborhood:
                try:
                    neighbor_idx = int(neighbor)
                except (TypeError, ValueError):
                    continue
                if neighbor_idx < 0 or neighbor_idx >= len(all_memories):
                    continue
                memory_str += self._memory_to_text(all_memories[neighbor_idx], neighbor_idx)
                if j >= k:
                    break
                j += 1
        return memory_str

    # ---- evolution (3 sequential plain-text calls) ----

    def process_memory(self, note: RobustMemoryNote) -> tuple:
        """Process a memory note for evolution using plain-text LLM calls.

        Uses up to 3 sequential calls (conditional):
          1. Evolution decision
          2. Strengthen details (skip if no strengthen)
          3. Update neighbors (skip if no update)
        """
        neighbor_memory, indices = self.find_related_memories(note.content, k=5, use_temporal=False)

        if len(indices) == 0:
            return False, note

        try:
            # ---- Call 1: Evolution decision ----
            decision_prompt = EVOLUTION_DECISION_PROMPT.format(
                context=note.context,
                content=note.content,
                keywords=note.keywords,
                nearest_neighbors_memories=neighbor_memory,
            )
            decision_response = self.llm_controller.llm.get_completion(decision_prompt)
            decision = parse_evolution_decision(decision_response)
            logger.debug("Evolution decision: %s", decision)

            if decision["decision"] == "NO_EVOLUTION":
                return False, note

            should_strengthen = decision["decision"] in ("STRENGTHEN", "STRENGTHEN_AND_UPDATE")
            should_update = decision["decision"] in ("UPDATE_NEIGHBOR", "STRENGTHEN_AND_UPDATE")

            # ---- Call 2: Strengthen details (conditional) ----
            if should_strengthen:
                strengthen_prompt = STRENGTHEN_DETAILS_PROMPT.format(
                    content=note.content,
                    keywords=note.keywords,
                    nearest_neighbors_memories=neighbor_memory,
                )
                strengthen_response = self.llm_controller.llm.get_completion(strengthen_prompt)
                strengthen = parse_strengthen_details(strengthen_response)
                logger.debug("Strengthen details: %s", strengthen)

                note.links.extend(strengthen["connections"])
                if strengthen["tags"]:
                    note.tags = strengthen["tags"]

            # ---- Call 3: Update neighbors (conditional) ----
            if should_update:
                update_prompt = UPDATE_NEIGHBORS_PROMPT.format(
                    content=note.content,
                    context=note.context,
                    nearest_neighbors_memories=neighbor_memory,
                    max_neighbor_idx=len(indices) - 1,
                    neighbor_count=len(indices),
                )
                update_response = self.llm_controller.llm.get_completion(update_prompt)
                neighbor_updates = parse_update_neighbors(update_response, len(indices))
                logger.debug("Neighbor updates: %s", neighbor_updates)

                noteslist = list(self.memories.values())
                notes_id = list(self.memories.keys())
                for i in range(min(len(indices), len(neighbor_updates))):
                    upd = neighbor_updates[i]
                    memorytmp_idx = indices[i]
                    if memorytmp_idx >= len(noteslist):
                        continue
                    notetmp = noteslist[memorytmp_idx]
                    if upd["tags"]:
                        notetmp.tags = upd["tags"]
                    if upd["context"]:
                        notetmp.context = upd["context"]
                    self.memories[notes_id[memorytmp_idx]] = notetmp

            return True, note

        except Exception as e:
            logger.error("Evolution failed for note %s: %s — storing without evolution", note.id, e)
            return False, note
