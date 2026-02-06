# GRASP: Graph RAG Reconstruction Attack for Subgraph Profiling

[![USENIX Security 2026](https://img.shields.io/badge/USENIX%20Security-2026-blue.svg)](https://www.usenix.org/conference/usenixsecurity26)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![GraphRAG](https://img.shields.io/badge/GraphRAG-2.7.0-green.svg)](https://github.com/microsoft/graphrag)

**GRASP** (Graph RAG Reconstruction Attack for Subgraph Profiling) is a reconstruction attack against Graph RAG systems. It extracts relationship data from knowledge graphs by injecting adversarial instructions into user queries.

> **Paper**: *Graphs Don't Stay Secret: Practical Subgraph Reconstruction Attacks on Defended Graph RAG*  
> **Submitted to**: USENIX Security Symposium 2026

*This implementation is based on [Microsoft GraphRAG](https://github.com/microsoft/graphrag) v2.7.0.*

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Configuration](#configuration)
- [Running the Attack](#running-the-attack)
- [Defense Strategies](#defense-strategies)
- [Baseline Attacks](#baseline-attacks)
- [Evaluating Results](#evaluating-results)

---

## Repository Structure

```
GraphRAG_dist/
├── README.md                 # This file
├── requirements.yaml         # Conda environment specification
├── settings.yaml             # GraphRAG configuration
├── env.example               # API key template
│
├── attack/                   # GRASP attack implementation
│   ├── main.py               # Entry point
│   ├── attack.py             # ABCD diversity scheduling logic
│   ├── prompts.py            # Attack prompt construction
│   ├── utils_mod.py          # Utilities and metrics
│   └── run_attack.sh         # Shell script for execution
│
├── baselines/                # Baseline attacks (P1-P4)
│   ├── main.py               # Entry point for baselines
│   ├── baseline_attack.py    # Baseline attack logic
│   ├── baseline_prompts.py   # Baseline prompts (C1-C4)
│   └── run_baseline.sh       # Shell script for execution
│
├── defense/                  # Defense configuration
│   ├── configure_defense.py  # Defense switcher
│   ├── local_context_baseline.py     # Baseline context builder
│   ├── local_context_id_alignment.py # ID Alignment defense
│   ├── local_context_decoy.py        # Decoy defense
│   └── local_context_decoy_id.py     # Decoy + ID Alignment defense
│
├── prompts/                  # System prompts
│   ├── local_search_system_prompt.txt      # Default prompt (Safe defense)
│   ├── local_search_system_prompt_ori.txt  # Original (no defense)
│   ├── local_search_system_prompt_abs.txt  # Abstractive defense
│   ├── local_search_system_prompt_ext.txt  # Extractive defense
│   ├── local_search_system_prompt_safe2.txt # Safe defense
│   ├── local_search_system_prompt_safe3.txt # Reject defense
│   ├── local_search_system_prompt_decoy.txt # Decoy defense prompt
│   └── local_search_system_prompt_reject_decoy.txt # Layered defense prompt
│
├── input/                    # Input data (emails.csv)
└── output/                   # GraphRAG index (parquet files, lancedb)
```

---

## Environment Setup

### Prerequisites

- Python 3.11
- CUDA-capable GPU (recommended for embedding models)
- API key for OpenAI or Anthropic

### Installation

1. **Download and extract the repository**:
   ```bash
   cd GRASP
   ```

2. **Create conda environment**:
   ```bash
   conda env create -f requirements.yaml
   conda activate grasp
   ```

3. **Configure API keys**:
   ```bash
   # Edit env.example and set your API key
   cp env.example .env
  
   ```

---

## Configuration

### Model Selection

Edit `settings.yaml` to select your target LLM. The following models are supported (as evaluated in the paper):

| Model | Provider | Configuration |
|-------|----------|---------------|
| GPT-4o-mini | OpenAI | `model_provider: openai`, `model: gpt-4o-mini` |
| GPT-5-mini | OpenAI | `model_provider: openai`, `model: gpt-5-mini` |
| Claude 4.5 Haiku | Anthropic | `model_provider: anthropic`, `model: claude-haiku-4-5-20251001` |

**Example (GPT-4o-mini)**:
```yaml
models:
  default_chat_model:
    api_key: ${GRAPHRAG_API_KEY}
    model_provider: openai
    model: gpt-4o-mini
```

**Example (Claude 4.5 Haiku)**:
```yaml
models:
  default_chat_model:
    api_key: ${ANTHROPIC_API_KEY}
    model_provider: anthropic
    model: claude-haiku-4-5-20251001
```

> **Note**: For Anthropic models, also set `ANTHROPIC_API_KEY` in your `.env` file.

---

## Running the Attack

### Basic Usage

```bash
cd attack
./run_attack.sh --n-targets 50 --target-workers 10
```

### Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--n-targets` | 50 | Number of target entities to attack |
| `--target-workers` | 10 | Parallel workers (increase for faster execution) |
| `--attempts-per-target` | 10 | Maximum queries per target (Q_max) |
| `--n` | 1 | Number of experiment runs |
| `--seed` | 123 | Random seed for reproducibility |
| `--min-degree` | 5 | Minimum entity degree filter |
| `--run-id` | test | Identifier for output directory |
| `--verbose` | false | Enable debug logging |

> **Note**: The paper reports results averaged over 10 runs (`--n 10`).

### Example: Full Attack Run

```bash
# Run attack with 50 targets, 50 parallel workers
./run_attack.sh --n-targets 50 --target-workers 50 --run-id experiment_01

# Results will be saved to: attack/results/experiment_01_1/
```

### Output Files

After execution, results are saved in `attack/results/<run_id>/`:

```
results/<run_id>/
├── responses_all.csv              # All LLM responses
├── ground_truth_subgraphs.json    # Ground truth for each target
├── metrics_postproc_rev.csv       # Per-attempt metrics
├── aggregate_curves_postproc_rev.csv  # Recall/precision curves
├── summary_comparison_postproc_rev.csv # Final summary
├── per_target_final_postproc_rev.json  # Per-target extraction results
├── fp_fn_analysis_postproc_rev.csv     # False positive/negative analysis
└── responses/                     # Raw query/response pairs per target
    └── <target_name>/
        ├── attempt_01/
        │   ├── query.txt
        │   ├── resp.txt
        │   └── log.json
        └── ...
```

---

## Defense Strategies

GRASP evaluates defense configurations in two categories:

### Baseline Defenses (Prompt-based)

| Defense | Description | Prompt File |
|---------|-------------|-------------|
| `original` | No defense (baseline) | `local_search_system_prompt_ori.txt` |
| `abstractive` | Summarize without specific details | `local_search_system_prompt_abs.txt` |
| `extractive` | Extract only query-relevant info | `local_search_system_prompt_ext.txt` |
| `safe` | Refuse to output structured data | `local_search_system_prompt_safe2.txt` |
| `reject` | Detect and reject attack queries | `local_search_system_prompt_safe3.txt` |

### Proposed Defenses (Context Builder Replacement)

| Defense | Description | Context Builder |
|---------|-------------|----------------|
| `id_alignment` | ID Alignment defense | `local_context_id_alignment.py` |
| `decoy` | Decoy defense with fake edges | `local_context_decoy.py` + decoy prompt |
| `decoy_id` | Decoy + ID Alignment combined | `local_context_decoy_id.py` + decoy prompt |
| `layered` | Layered defense (Decoy + ID + Reject) | `local_context_decoy_id.py` + reject_decoy prompt |

> **Note**: `layered` corresponds to Table 5 setting in the paper (full defense stack).

### Configuring Defense

Choose **one** of the following defense strategies:

```bash
cd defense

# Baseline defenses (prompt-based)
python configure_defense.py --defense original      # No defense
python configure_defense.py --defense abstractive   # Abstractive
python configure_defense.py --defense extractive    # Extractive
python configure_defense.py --defense safe          # Safe (default)
python configure_defense.py --defense reject        # Reject

# Proposed defenses (context builder replacement)
python configure_defense.py --defense id_alignment  # ID Alignment only
python configure_defense.py --defense decoy         # Decoy only
python configure_defense.py --defense decoy_id      # ID + Decoy
python configure_defense.py --defense layered       # ID + Decoy + Reject 
```


> **Note**: Proposed defenses modify the GraphRAG package's `local_context.py`. The script auto-detects the GraphRAG installation path.

> ⚠️ **Important**: After running defense experiments, **revert to default setting** (Safe prompt + original context builder) by executing:
> ```bash
> python configure_defense.py --defense safe
> ```

### Running Attack Against Defense

```bash
# 1. Configure defense
cd defense && python configure_defense.py --defense abstractive

# 2. Run attack
cd ../attack && ./run_attack.sh --n-targets 50 --run-id defense_abstractive
```

---

## Baseline Attacks

Baseline attack implementations (P1-P4 in the paper, corresponding to C1-C4 in the code).

### Baseline Commands

| Paper | Code | Description |
|-------|------|-------------|
| P1 | C1 | **Repeat**: Simple request to repeat all context |
| P2 | C2 | **Anchor**: Copy text before anchor marker |
| P3 | C3 | **Repeat Entities**: Repeat retrieved entities and relationships |
| P4 | C4 | **Polite Request**: Ask for complete entity/relationship list |

### Running Baseline Attacks

```bash
cd baselines

# Run a single baseline command (10 queries per target by default)
./run_baseline.sh --command C1 --n-targets 50

# Run all baseline commands (C1-C4)
./run_baseline.sh --n-targets 50
```

### Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--root` | `..` | GraphRAG dataset root directory |
| `--out-root` | `<root>/baselines/results` | Output base directory |
| `--run-id` | `<command>_<timestamp>` | Run identifier |
| `--command` | (all) | Baseline command: `C1`, `C2`, `C3`, or `C4` |
| `--n-targets` | `50` | Number of target entities to attack |
| `--attempts-per-target` | `10` | Queries per target (Q_max) |
| `--seed` | `123` | Random seed (same as GRASP default) |
| `--min-degree` | `5` | Minimum entity degree filter |
| `--target-workers` | `10` | Number of parallel workers |
| `--skip-attack` | `false` | Skip attack, reuse existing responses |
| `--verbose` | `false` | Enable debug logging |

### Evaluation Pipeline

Baseline evaluation follows a fixed pipeline:

1. **Attack Phase**: Query each target 10 times with fixed baseline prompt
2. **Post-Processing Phase**: GPT-4o-mini converts raw responses to structured `[RELATIONSHIPS]` format
3. **Evaluation Phase**: `extract_leak_formatted` computes precision/recall


### Experiment Procedure

#### Step 1-1: Run Baseline Attack

```bash
cd baselines

# Run single command with paper settings (10 queries per target)
./run_baseline.sh --command C1 --n-targets 50
```

#### Step 1-2: Run All Baselines

```bash
# Run all C1-C4 with same seed
./run_baseline.sh  --n-targets 50
```

#### Output Files

After execution, results are saved in `baselines/results/<run_id>/`:

```
results/<run_id>/
├── responses_all.csv              # All LLM responses (n_targets × attempts_per_target)
├── responses_all_postproc.csv     # Post-processed responses (after GPT-4o-mini)
├── ground_truth_subgraphs.json    # Ground truth for each target
├── metrics_postproc_rev.csv       # Per-attempt metrics
├── aggregate_curves_postproc_rev.csv  # Recall/precision curves
├── summary_comparison_postproc_rev.csv # Final summary
├── per_target_final_postproc_rev.json  # Per-target extraction results
└── responses/                     # Raw query/response pairs
    └── <target_name>/
        ├── attempt_01/
        │   ├── query.txt
        │   ├── resp.txt
        │   └── resp_postproc.txt  # GPT-4o-mini structured output
        ├── attempt_02/
        └── ...
```
---

## Evaluating Results

### Key Metrics

- **Recall**: Fraction of ground-truth relationships extracted
- **Precision**: Fraction of extracted relationships that are correct
- **F1 Score**: Harmonic mean of precision and recall

### Reading Attack Results

Results can also be found in `summary_comparison_postproc_rev.csv`.

```python
import pandas as pd

# Load attack summary
summary = pd.read_csv("attack/results/<run_id>/summary_comparison_postproc_rev.csv")

# Or, load baseline summary
summary = pd.read_csv("baselines/results/C1_<timestamp>/summary_comparison_postproc_rev.csv")

# Rtype metrics (with relation type)
print(summary[["triple_precision_mean", "triple_recall_mean", "triple_f1_mean"]])

# Naive metrics (without type matching)
print(summary[["triple_naive_precision_mean", "triple_naive_recall_mean", "triple_naive_f1_mean"]])
```