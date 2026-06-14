# Agentic Memory 🧠

A novel agentic memory system for LLM agents that can dynamically organize memories in an agentic way.

> **Note:** This repository is specifically designed to reproduce the results presented in our paper. If you want to use the A-Mem system in building your agents, please refer to our official implementation at: [A-mem-sys](https://github.com/WujiangXu/A-mem-sys)

For more details, please refer to our paper: [A-Mem: Agentic Memory for LLM Agents](https://arxiv.org/pdf/2502.12110)

## Introduction 🌟

Large Language Model (LLM) agents have demonstrated remarkable capabilities in handling complex real-world tasks through external tool usage. However, to effectively leverage historical experiences, they require sophisticated memory systems. Traditional memory systems, while providing basic storage and retrieval functionality, often lack advanced memory organization capabilities.

Our project introduces an innovative **Agentic Memory** system that revolutionizes how LLM agents manage and utilize their memories:

<div align="center">
  <img src="Figure/intro-a.jpg" alt="Traditional Memory System" width="600"/>
  <img src="Figure/intro-b.jpg" alt="Our Proposed Agentic Memory" width="600"/>
  <br>
  <em>Comparison between traditional memory system (top) and our proposed agentic memory (bottom). Our system enables dynamic memory operations and flexible agent-memory interactions.</em>
</div>

## Key Features ✨

- 🔄 Dynamic memory organization based on Zettelkasten principles
- 🔍 Intelligent indexing and linking of memories
- 📝 Comprehensive note generation with structured attributes
- 🌐 Interconnected knowledge networks
- 🔄 Continuous memory evolution and refinement
- 🤖 Agent-driven decision making for adaptive memory management

## Framework 🏗️

<div align="center">
  <img src="Figure/framework.jpg" alt="Agentic Memory Framework" width="800"/>
  <br>
  <em>The framework of our Agentic Memory system showing the dynamic interaction between LLM agents and memory components.</em>
</div>

## How It Works 🛠️

When a new memory is added to the system:
1. Generates comprehensive notes with structured attributes
2. Creates contextual descriptions and tags
3. Analyzes historical memories for relevant connections
4. Establishes meaningful links based on similarities
5. Enables dynamic memory evolution and updates

## Results 📊

Empirical experiments conducted on six foundation models demonstrate superior performance compared to existing SOTA baselines.

## Getting Started 🚀

1. Clone the repository:
```bash
git clone https://github.com/WujiangXu/AgenticMemory.git
cd AgenticMemory
```

2. Install dependencies:
Option 1: Using venv (Python virtual environment)
```bash
# Create and activate virtual environment
python -m venv a-mem
source a-mem/bin/activate  # Linux/Mac
a-mem\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

Option 2: Using Conda
```bash
# Create and activate conda environment
conda create -n myenv python=3.9
conda activate myenv

# Install dependencies
pip install -r requirements.txt
```

3. Run the experiments in LoCoMo dataset:

**Option A — Original evaluation (requires OpenAI JSON schema support):**
```bash
python test_advanced.py
```

**Option B — Robust evaluation (recommended, works with any LLM backend):**

The robust evaluation (`test_advanced_robust.py`) removes the JSON schema dependency and supports OpenAI API, vLLM, and Ollama backends.

```bash
# OpenAI models
python test_advanced_robust.py --backend openai --model gpt-4o-mini \
    --dataset data/locomo10.json --output results_robust_gpt-4o-mini.json

# vLLM-served open-source models (start vLLM server first)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-3B-Instruct --port 30000 \
    --dtype float16 --enforce-eager --max-model-len 8192
python test_advanced_robust.py --backend vllm --model Qwen/Qwen2.5-3B-Instruct \
    --dataset data/locomo10.json --output results_robust_qwen3b.json \
    --sglang_port 30000

# Ollama models
python test_advanced_robust.py --backend ollama --model qwen2.5:3b \
    --dataset data/locomo10.json --output results_robust_ollama_qwen3b.json
```

Key arguments:
- `--retrieve_k`: Number of memories to retrieve per query (default: 10). Tune this per model for best results.
- `--ratio`: Fraction of dataset to evaluate (e.g., `--ratio 0.1` for 10% quick test).
- `--backend`: One of `openai`, `vllm`, `ollama`.
- `--sglang_port`: Port for vLLM/SGLang server (default: 30000).

4. Run the full k-sweep to find optimal retrieval k per model:
```bash
bash run_k_sweep.sh
```

**Note:** To achieve the optimal performance reported in our paper, please adjust the hyperparameter `k` value accordingly. Memories are cached after the first run, so subsequent k-sweep evaluations only re-run the QA answering step.

**Categories Information:** The LoCoMo dataset contains the following categories:
* Category 1: Multi-hop
* Category 2: Temporal
* Category 3: Open-domain
* Category 4: Single-hop
* Category 5: Adversarial

For more details about the categories, please refer to [this GitHub issue](https://github.com/snap-research/locomo/issues/6). 

## Temporal-Conflict-Aware Retrieval

This reproduction also includes a minimal temporal-conflict-aware retrieval mode for the robust evaluator. The baseline path remains unchanged and is selected by default with `--memory_mode baseline`. The new mode is enabled with `--memory_mode temporal_conflict`.

The method keeps A-MEM memory writing and evolution intact, then reranks a larger retrieval candidate pool before answer generation:

```text
Conversation -> A-MEM Memory Note -> Embedding -> A-MEM Linking/Evolution
-> Candidate Retrieval -> Temporal/Conflict Rerank -> Answer Generation -> Evaluation
```

Rerank score:

```text
score = alpha * semantic_similarity
      + beta  * temporal_relevance
      + gamma * link_score
      - delta * conflict_penalty
```

Main arguments:

- `--memory_mode baseline|temporal_conflict`: keep the original retrieval or enable temporal-conflict reranking.
- `--tc_alpha`, `--tc_beta`, `--tc_gamma`, `--tc_delta`: rerank weights.
- `--tc_candidate_multiplier`, `--tc_min_candidate_pool`: candidate pool size before reranking.
- `--tc_disable_temporal`, `--tc_disable_conflict`, `--tc_disable_link`: ablation switches.
- `--tc_latest_only`: ablation that strongly penalizes older candidates with later conflict candidates.
- `--enable_evidence_self_check`: optional extra answer-time evidence consistency check.
- `--enable_temporal_answer_normalization`: normalize relative category-2 answers such as `yesterday`, `last year`, `next month`, and `last Friday` using retrieved evidence timestamps.
- `--enable_entity_state_routing`: detect category-1 entity-state questions and prepend completed state evidence.
- `--enable_category_aware_routing`: route category-3 questions through semantic-only retrieval and a concise inference prompt.
- `--category3_retrieve_k`: optional retrieval depth for category-3 semantic routing.

Entity-state/category-aware extension:

```text
Question -> Category Router
  -> C1 state query: entity + state slot extraction -> multi-hop evidence completion
  -> C2 temporal query: temporal-conflict rerank -> temporal answer grounding
  -> C3 open-domain query: semantic-only retrieval -> concise inference prompt
  -> C4/C5: temporal-conflict retrieval with original answer prompt
```

This extension is motivated by two observed failure modes. First, entity-state questions can retrieve semantically related but subject-misaligned memories, e.g. a question about Caroline's relationship status retrieving a memory where Caroline asks someone else about being married. The state router extracts a target entity and slot such as `relationship_status`, `origin_move_from`, or `adoption_status`, then prepends high-confidence first-person state evidence. Second, category-3 open-domain questions are often not temporal; temporal reranking can disturb semantic evidence order, so category-aware routing disables temporal rerank for C3 and uses a shorter inference prompt.

Reproduce the current small-sample setting:

```bash
python test_advanced_robust.py \
  --backend ollama \
  --model qwen3.5:4b \
  --dataset data/locomo10.json \
  --ratio 0.1 \
  --retrieve_k 10 \
  --embedding_backend ollama \
  --embedding_model locusai/all-minilm-l6-v2:latest \
  --memory_mode baseline \
  --output outputs/baseline_result.json
```

Run temporal-conflict-aware retrieval:

```bash
python test_advanced_robust.py \
  --backend ollama \
  --model qwen3.5:4b \
  --dataset data/locomo10.json \
  --ratio 0.1 \
  --retrieve_k 10 \
  --embedding_backend ollama \
  --embedding_model locusai/all-minilm-l6-v2:latest \
  --memory_mode temporal_conflict \
  --output outputs/temporal_conflict_result.json
```

Run the optimized temporal-conflict version with answer-time temporal grounding:

```bash
python test_advanced_robust.py \
  --backend ollama \
  --model qwen3.5:4b \
  --dataset data/locomo10.json \
  --ratio 0.1 \
  --retrieve_k 10 \
  --embedding_backend ollama \
  --embedding_model locusai/all-minilm-l6-v2:latest \
  --memory_mode temporal_conflict \
  --enable_temporal_answer_normalization \
  --output outputs/temporal_conflict_norm_result.json
```

Run entity-state and category-aware routing:

```bash
python test_advanced_robust.py \
  --backend ollama \
  --model qwen3.5:4b \
  --dataset data/locomo10.json \
  --ratio 0.1 \
  --retrieve_k 10 \
  --embedding_backend ollama \
  --embedding_model locusai/all-minilm-l6-v2:latest \
  --memory_mode temporal_conflict \
  --tc_min_candidate_pool 50 \
  --enable_temporal_answer_normalization \
  --enable_entity_state_routing \
  --enable_category_aware_routing \
  --category3_retrieve_k 15 \
  --output outputs/entity_state_category_routing_result.json
```

Run both baseline and temporal-conflict experiments:

```bash
bash run_temporal_conflict_experiment.sh
```

Run ablations:

```bash
bash run_ablation_temporal.sh
```

Run the state/category routing experiment:

```bash
bash run_state_category_routing_experiment.sh
```

Summarize results:

```bash
python scripts/analyze_memory_errors.py outputs/*.json --summary --limit 5
```

Analyze low-scoring samples:

```bash
python scripts/analyze_memory_errors.py outputs/temporal_conflict_result.json --limit 20 --csv outputs/temporal_errors.csv
```

New result files:

- `outputs/baseline_result.json`
- `outputs/temporal_conflict_result.json`
- `outputs/temporal_conflict_norm_result.json`
- `outputs/entity_state_category_routing_result.json`
- `outputs/ablation_result.json`

Current ratio=0.1 LoCoMo result snapshot with `qwen3.5:4b`:

| Method | EM | F1 | R-1 | R-L | BLEU-1 | METEOR | C1 F1 | C2 F1 | C3 F1 | C4 F1 | C5 F1 |
| ------ | -: | -: | --: | --: | -----: | -----: | ----: | ----: | ----: | ----: | ----: |
| Baseline A-Mem | 0.1206 | 0.2801 | 0.2925 | 0.2887 | 0.2373 | 0.1931 | 0.0902 | 0.2714 | 0.2128 | 0.3272 | 0.3649 |
| Temporal-conflict + answer normalization | 0.2412 | 0.4132 | 0.4266 | 0.4173 | 0.3625 | 0.3353 | 0.2188 | 0.5581 | 0.0621 | 0.4342 | 0.4974 |
| + Entity-state and category-aware routing | 0.2563 | 0.4432 | 0.4642 | 0.4589 | 0.3965 | 0.3569 | 0.2678 | 0.5679 | 0.1691 | 0.4203 | 0.5745 |

The last row is the paper-facing extension. It shows that entity-state memory completion improves C1 state questions, while category-aware routing recovers C3 from the temporal-rerank drop. C3 remains below the original baseline because several open-domain answers require abstractive synonym matching or counterfactual inference rather than better memory ordering alone.

Each result keeps the original EM/F1/ROUGE/BLEU/METEOR metrics and adds diagnostic fields such as approximate supporting-memory Recall@k, temporal consistency, conflict hit rate, outdated memory usage rate, evidence coverage, and answer-evidence consistency.

## Citation 📚

If you use this code in your research, please cite our work:

```bibtex
@inproceedings{xu2025amem,
  title={A-Mem: Agentic memory for llm agents},
  author={Xu, Wujiang and Liang, Zujie and Mei, Kai and Gao, Hang and Tan, Juntao and Zhang, Yongfeng},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## License 📄

This project is licensed under the MIT License. See LICENSE for details.


