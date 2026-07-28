# ReLTEx: Reliable LLM-Based Taxonomy Expansion

> Official implementation of **ReLTEx**, a framework for structure-aware taxonomy expansion using Large Language Models.

ReLTEx expands existing taxonomies by combining **LLM-based concept generation** with **structure-aware validation**, allowing new concepts to be added recursively while preserving taxonomic consistency. Unlike purely generative approaches, ReLTEx verifies every generated parent-child relation before insertion using semantic, classifier-based, or LLM-based validation strategies.

The repository contains the complete implementation used in our paper, including the expansion pipeline, validation modules, evaluation metrics, human evaluation resources, and ablation studies.

---

## ✨ Highlights

- Recursive taxonomy expansion from a seed taxonomy
- Hierarchical context-aware prompting
- Multiple interchangeable validation modules
  - Semantic Similarity
  - Context-aware Semantic Validation
  - LLM-as-a-Judge
  - Path-aware Relation Classifier
- Adaptive expansion stopping
- Automatic, human, and LITE evaluation
- Support for multiple LLMs through Ollama

---

# Repository Organization

```
ReLTEx/
│
├── ReLTEx.py
│   Main expansion pipeline.
│
├── train_taxonomy_edge_classifier_with_path.py
│   Train the path-aware taxonomy classifier.
│
├── SemEval/
│   SemEval-2016 Environment benchmark.
│
├── schema.org/
│   Schema.org benchmark.
│
├── Evaluation_metrics/
│   Automatic evaluation metrics.
│
├── human_eval_samples/
│   Human evaluation benchmark.
│
├── LITE_eval/
│   LITE benchmark.
│
├── ablation_study/
│   Ablation experiments.
│
└── README.md
```

---

# Pipeline

ReLTEx follows a modular expansion pipeline:

```
Seed Taxonomy
      │
      ▼
Context Construction
      │
      ▼
LLM Candidate Generation
      │
      ▼
Structure-aware Validation
      │
      ▼
Adaptive Expansion
      │
      ▼
Expanded Taxonomy
      │
      ▼
Evaluation
```

Each generated concept is validated before being inserted into the taxonomy, substantially reducing invalid hierarchical relations and semantic drift.

---

# Validation Modules

ReLTEx provides multiple validation strategies that can be used independently or compared experimentally.

| Validator                | Description                                                 |
| ------------------------ | ----------------------------------------------------------- |
| Semantic Similarity      | Filters candidates using embedding similarity               |
| Context-aware Similarity | Incorporates surrounding taxonomy context during validation |
| LLM-as-a-Judge           | Uses an LLM to verify parent-child relations                |
| Path-aware Classifier    | Binary classifier trained on taxonomy paths                 |

---

# Benchmarks

The repository includes experiments on two taxonomy benchmarks.

## SemEval-2016 Environment

```
SemEval/
├── raw_data/
├── split_data/
├── enriched_for_masked/
└── full_pipeline_*/
```

## Schema.org

```
schema.org/
├── raw_data/
├── split_data/
├── enriched_for_masked/
└── full_pipeline_*/
```

Both benchmarks include the original taxonomy, masked evaluation split, generated expansions, and experimental outputs.

---

# Evaluation

The repository implements the evaluation protocol introduced in the paper.

### Automatic Metrics

- Recall@K
- Soft Recall
- Mean Reciprocal Rank (MRR)
- Wu & Palmer Similarity

Implementation:

```
Evaluation_metrics/
```

---

### Human Evaluation

```
human_eval_samples/
```

Contains anonymized samples used for manual assessment of generated taxonomies.

---

### LITE Evaluation

```
LITE_eval/
```

Contains prompts, generated responses, and evaluation summaries for the LITE benchmark.

---

# Ablation Studies

The repository contains all ablation experiments reported in the paper, including

- validation strategy comparison
- threshold selection
- context construction comparison

located in

```
ablation_study/
```

---

# Running ReLTEx

### Train the classifier on the seed taxonomy

```bash
python train_taxonomy_edge_classifier_with_path.py
```

### Run taxonomy expansion

```bash
python ReLTEx.py ...
```
