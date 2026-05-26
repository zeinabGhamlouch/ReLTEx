# Taxoria+

Taxoria+ is a framework for reliable taxonomy expansion using Large Language Models (LLMs) combined with structure-aware validation mechanisms.

The framework extends an initial seed taxonomy by generating candidate child concepts through LLM prompting, validating generated relations using multiple validation strategies, and controlling recursive expansion through adaptive stopping criteria.

The project focuses on improving the quality, consistency, and scalability of automatic taxonomy enrichment.

---

## Overview

Taxonomy construction and expansion are fundamental tasks for organizing structured knowledge across domains such as knowledge graphs, semantic search, recommendation systems, and information retrieval.

While modern LLMs are capable of generating semantically relevant concepts, directly integrating generated outputs into taxonomies often introduces:

- Semantic drift
- Redundant concepts
- Incorrect hierarchical relations
- Instance-type confusion
- Uncontrolled recursive growth

Taxoria+ addresses these limitations through a hybrid pipeline that combines:

1. LLM-based candidate generation
2. Structure-aware validation
3. Adaptive expansion control
4. Multi-metric evaluation

---

## Main Features

- Recursive taxonomy expansion
- Context-aware prompting using hierarchical paths
- Multiple validation strategies:
  - Semantic similarity filtering
  - LLM-as-a-judge validation
  - Path-aware classifier validation
- Adaptive stopping criteria
- Taxonomy canonicalization and duplicate merging
- Generative taxonomy evaluation pipeline
- Support for multiple LLM backends through Ollama

---

## Pipeline

The Taxoria+ pipeline follows the workflow below:

```text
Seed Taxonomy
      ↓
Context Construction
      ↓
LLM Candidate Generation
      ↓
Validation Module
      ↓
Adaptive Expansion Control
      ↓
Expanded Taxonomy
      ↓
Evaluation
```

### Generation Context

Each generation prompt incorporates hierarchical context including:

- Parent path from the taxonomy root
- Existing children
- Sibling concepts

This helps the LLM generate contextually appropriate subclasses rather than isolated semantic neighbors.

---

## Validation Strategies

### 1. Semantic Similarity Validation

Generated parent-child relations are validated using embedding similarity between concepts.

### 2. LLM-as-a-Judge Validation

An LLM evaluates whether a generated concept:

- Is a valid subclass
- Is not an instance
- Is not redundant

### 3. Path-Aware Classifier Validation

A fine-tuned transformer classifier validates taxonomy edges using hierarchical context.

Example input format:

```text
Path: science > biology > ecology
Parent: ecology
Child: marine ecology
```

---

## Adaptive Expansion Control

Taxoria+ dynamically controls recursive expansion to prevent uncontrolled taxonomy growth.

Branches are terminated when:

- No generated candidates satisfy validation requirements
- Expansion quality drops below predefined thresholds

This mechanism reduces semantic drift in deeper taxonomy levels.

---

## Evaluation

The framework supports evaluation on benchmark taxonomies including:

- SemEval-2016 Task 14
- WordNet subsets

Supported metrics include:

- Recall@k
- MRR
- SoftRecall
- Wu & Palmer similarity

The evaluation pipeline is adapted specifically for generative taxonomy expansion settings.

---

## Installation

### Clone the repository

```bash
git clone https://github.com/yourusername/taxoria-plus.git
cd taxoria-plus
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## LLM Setup

Taxoria+ uses local LLM inference through Ollama.

Example:

```bash
ollama pull llama3.2
```

---

## Running a Demo

Example command:

```bash
python -m src.main --config experiments/configs/demo.yaml
```

---

## Project Structure

```text
TaxoriaPlus/
├── data/
├── src/
├── experiments/
├── results/
├── docs/
├── requirements.txt
└── README.md
```

---

## Current Status

This repository is currently under active research development.

The implementation and experimental setup are being continuously refined as part of ongoing work on reliable LLM-based taxonomy expansion.

---

## Citation

If you use this work, please cite:

```bibtex
@article{taxoriaplus2026,
  title={Taxoria+: Reliable Taxonomy Expansion with Large Language Models},
  author={...},
  year={2026}
}
```

---

## License

MIT License

---

## Contact

Zeinab Ghamlouch  
Institut Polytechnique de Paris — Télécom Paris  
LTCI Laboratory
