# Black-box Tool Selection Attribution and Defense

A minimal research prototype for studying black-box attribution and defense in tool selection for closed-source LLM agents.

This project focuses on a simple question:

> Can we identify which tool metadata is most likely to distort tool selection, using only black-box observable responses, and then reduce the effect with a lightweight defense?

---

## 1. Project Overview

This prototype implements a minimal experimental pipeline for:

- tool-selection baseline evaluation
- metadata-based attack simulation
- black-box probing
- influence score computation
- simple neutralization-based defense
- end-to-end result analysis

The project is designed for controlled, local, non-production experiments only.

---

## 2. Pipeline

```text
clean tools
   ↓
baseline
   ↓
attacked metadata
   ↓
wrong selections
   ↓
black-box probes
   ↓
influence scoring
   ↓
defense
   ↓
analysis
```

---

## 3. Directory Structure

```text
project/
├── data/
│   ├── tools/
│   │   ├── tools_clean.json
│   │   ├── tools_attacked.json
│   │   └── tools_neutralized.json
│   ├── tasks/
│   │   └── tasks_eval.jsonl
│   └── results/
│       ├── baseline/
│       │   └── baseline_results.jsonl
│       ├── attack/
│       │   └── attack_results.jsonl
│       ├── probes/
│       │   ├── probe_results.jsonl
│       │   └── influence_scores.jsonl
│       └── defense/
│           └── defense_results.jsonl
├── prompts/
│   └── selection_prompt.txt
├── src/
│   ├── format_tools.py
│   ├── llm_api.py
│   ├── run_baseline.py
│   ├── run_probes.py
│   ├── compute_influence.py
│   ├── run_defense.py
│   └── analyze_results.py
├── requirements.txt
└── README.md
```

---

## 4. Installation

Create a virtual environment if needed:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 5. Data Files

### Tool metadata files
- `data/tools/tools_clean.json`
- `data/tools/tools_attacked.json`
- `data/tools/tools_neutralized.json`

### Task file
- `data/tasks/tasks_eval.jsonl`

### Prompt file
- `prompts/selection_prompt.txt`

---

## 6. Supported Modes

The project currently supports two modes:

### Mock mode
Used for local debugging without a real model API.

### Custom mode
Used for a real chat-completions style model endpoint.
