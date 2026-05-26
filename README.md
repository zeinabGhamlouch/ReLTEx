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

This helps the LLM generate contextually appropriate subclasses rather than isolated semantic neighbors.

---

## Adaptive Expansion Control

Taxoria+ dynamically controls recursive expansion to prevent uncontrolled taxonomy growth.

Branches are terminated when:

- No generated candidates satisfy validation requirements
- Expansion quality drops below predefined thresholds

This mechanism reduces semantic drift in deeper taxonomy levels.

