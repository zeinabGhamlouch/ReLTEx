import argparse
import json
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def canonicalize_name(name: str) -> str:
    if not isinstance(name, str):
        return ""

    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    name = name.replace("_", " ").replace("-", " ")
    name = name.lower()
    name = re.sub(r"[^a-z0-9\s]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def load_taxonomy(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_edges_nodes_and_relations(tree: dict):
    """
    Returns:
        positive_examples: list of dicts with parent, child, parent_path
        all_nodes: set of node names
        parent_to_children: dict[parent] = set(children)
        child_to_parents: dict[child] = set(parents)
        node_depth: dict[node] = minimum depth found
        grandparent_edges: set of (grandparent, grandchild)
        node_to_paths: dict[node] = list of paths to that node
    """
    positive_examples = []
    all_nodes: Set[str] = set()
    parent_to_children: Dict[str, Set[str]] = {}
    child_to_parents: Dict[str, Set[str]] = {}
    node_depth: Dict[str, int] = {}
    grandparent_edges: Set[Tuple[str, str]] = set()
    node_to_paths: Dict[str, List[List[str]]] = {}

    def dfs(node: dict, current_path=None, parent_name=None, grandparent_name=None, depth=0):
        if current_path is None:
            current_path = []

        node_name = node.get("name")
        if not node_name:
            return

        path_to_node = current_path + [node_name]
        all_nodes.add(node_name)
        node_to_paths.setdefault(node_name, []).append(path_to_node)

        if node_name not in node_depth:
            node_depth[node_name] = depth
        else:
            node_depth[node_name] = min(node_depth[node_name], depth)

        if parent_name is not None:
            parent_path = current_path  # path ending at parent
            positive_examples.append(
                {
                    "parent": parent_name,
                    "child": node_name,
                    "parent_path": parent_path.copy(),
                }
            )
            parent_to_children.setdefault(parent_name, set()).add(node_name)
            child_to_parents.setdefault(node_name, set()).add(parent_name)

        if grandparent_name is not None:
            grandparent_edges.add((grandparent_name, node_name))

        for child in node.get("children", []):
            dfs(
                child,
                current_path=path_to_node,
                parent_name=node_name,
                grandparent_name=parent_name,
                depth=depth + 1,
            )

    dfs(tree)
    return (
        positive_examples,
        all_nodes,
        parent_to_children,
        child_to_parents,
        node_depth,
        grandparent_edges,
        node_to_paths,
    )


def build_sibling_map(parent_to_children: Dict[str, Set[str]]) -> Dict[str, Set[str]]:
    sibling_map: Dict[str, Set[str]] = {}

    for _, children in parent_to_children.items():
        children = list(children)
        for child in children:
            sibling_map.setdefault(child, set()).update(
                {c for c in children if c != child}
            )

    return sibling_map


def build_negative_examples(
    positive_examples: List[dict],
    all_nodes: Set[str],
    parent_to_children: Dict[str, Set[str]],
    sibling_map: Dict[str, Set[str]],
    node_depth: Dict[str, int],
    grandparent_edges: Set[Tuple[str, str]],
    negatives_per_positive: int = 3,
    seed: int = 42,
) -> List[dict]:
    random.seed(seed)

    positive_edge_set = {(ex["parent"], ex["child"]) for ex in positive_examples}
    negative_examples: List[dict] = []
    negative_edge_set: Set[Tuple[str, str, Tuple[str, ...]]] = set()
    all_nodes_list = list(all_nodes)

    depth_to_nodes: Dict[int, List[str]] = {}
    for node, depth in node_depth.items():
        depth_to_nodes.setdefault(depth, []).append(node)

    def try_add(parent, child, parent_path):
        key = (parent, child, tuple(parent_path))
        if (
            parent != child
            and canonicalize_name(parent) != canonicalize_name(child)
            and (parent, child) not in positive_edge_set
            and key not in negative_edge_set
        ):
            negative_edge_set.add(key)
            negative_examples.append(
                {
                    "parent": parent,
                    "child": child,
                    "parent_path": parent_path.copy(),
                }
            )
            return True
        return False

    for ex in positive_examples:
        parent = ex["parent"]
        child = ex["child"]
        parent_path = ex["parent_path"]

        local_negatives = []

        # 1) reversed edge
        local_negatives.append((child, parent, parent_path))

        # 2) sibling confusion
        siblings = list(sibling_map.get(child, []))
        for sib in siblings:
            local_negatives.append((child, sib, parent_path))
            local_negatives.append((sib, child, parent_path))

        # 3) grandparent confusion
        for gp, gc in grandparent_edges:
            if gc == child:
                gp_path = parent_path[:-1] if len(parent_path) > 1 else parent_path
                local_negatives.append((gp, child, gp_path))

        # 4) same-depth wrong child for same parent
        child_depth = node_depth.get(child)
        if child_depth is not None:
            same_depth_nodes = depth_to_nodes.get(child_depth, [])
            for other in same_depth_nodes:
                if other != child:
                    local_negatives.append((parent, other, parent_path))

        # 5) nearby confusions
        true_children = parent_to_children.get(parent, set())
        for other_parent, other_children in parent_to_children.items():
            if other_parent == parent:
                continue
            if child in other_children:
                local_negatives.append((other_parent, child, parent_path))
            for other_child in other_children:
                if other_child not in true_children and other_child != child:
                    local_negatives.append((parent, other_child, parent_path))

        # 6) a few random wrong pairs
        random.shuffle(all_nodes_list)
        for other in all_nodes_list[:10]:
            local_negatives.append((parent, other, parent_path))

        seen_local = set()
        filtered_local = []

        for neg_parent, neg_child, neg_path in local_negatives:
            key = (neg_parent, neg_child, tuple(neg_path))
            if key not in seen_local:
                seen_local.add(key)
                filtered_local.append((neg_parent, neg_child, neg_path))

        added = 0
        for neg_parent, neg_child, neg_path in filtered_local:
            if try_add(neg_parent, neg_child, neg_path):
                added += 1
            if added >= negatives_per_positive:
                break

    return negative_examples


def make_text_input(parent_path: List[str], parent: str, child: str) -> str:
    path_str = " > ".join(parent_path) if parent_path else parent
    return f"Path: {path_str} [SEP] Parent: {parent} [SEP] Child: {child}"


@dataclass 
class EdgeExample:
    text: str
    label: int


class EdgeDataset(Dataset):
    def __init__(self, examples: List[EdgeExample], tokenizer, max_length: int = 192):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex.text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(ex.label, dtype=torch.long)
        return item


def build_examples(
    positive_examples: List[dict],
    negative_examples: List[dict],
) -> List[EdgeExample]:
    examples: List[EdgeExample] = []

    for ex in positive_examples:
        examples.append(
            EdgeExample(
                text=make_text_input(ex["parent_path"], ex["parent"], ex["child"]),
                label=1,
            )
        )

    for ex in negative_examples:
        examples.append(
            EdgeExample(
                text=make_text_input(ex["parent_path"], ex["parent"], ex["child"]),
                label=0,
            )
        )

    random.shuffle(examples)
    return examples


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
    }


def train_model(
    taxonomy_path: str,
    model_name: str,
    output_dir: str,
    negatives_per_positive: int = 3,
    test_size: float = 0.2,
    seed: int = 42,
    epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
):
    taxonomy = load_taxonomy(taxonomy_path)

    (
        positive_examples,
        all_nodes,
        parent_to_children,
        child_to_parents,
        node_depth,
        grandparent_edges,
        node_to_paths,
    ) = collect_edges_nodes_and_relations(taxonomy)

    sibling_map = build_sibling_map(parent_to_children)

    negative_examples = build_negative_examples(
        positive_examples=positive_examples,
        all_nodes=all_nodes,
        parent_to_children=parent_to_children,
        sibling_map=sibling_map,
        node_depth=node_depth,
        grandparent_edges=grandparent_edges,
        negatives_per_positive=negatives_per_positive,
        seed=seed,
    )

    print(f"Num positive examples: {len(positive_examples)}")
    print(f"Num negative examples: {len(negative_examples)}")

    examples = build_examples(positive_examples, negative_examples)

    if len(examples) < 4:
        raise ValueError("Too few examples to train.")

    labels_for_stratify = [ex.label for ex in examples]

    train_examples, test_examples = train_test_split(
        examples,
        test_size=test_size,
        random_state=seed,
        stratify=labels_for_stratify,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    train_dataset = EdgeDataset(train_examples, tokenizer)
    test_dataset = EdgeDataset(test_examples, tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    eval_results = trainer.predict(test_dataset)
    preds = np.argmax(eval_results.predictions, axis=-1)
    labels = eval_results.label_ids

    print("\n=== Final Evaluation ===")
    print(classification_report(labels, preds, digits=4, zero_division=0))
    print(f"Accuracy: {accuracy_score(labels, preds):.4f}")
    print(f"F1:       {f1_score(labels, preds, zero_division=0):.4f}")

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metadata = {
        "taxonomy_path": taxonomy_path,
        "base_model": model_name,
        "num_positive_examples": len(positive_examples),
        "num_negative_examples": len(negative_examples),
        "negatives_per_positive": negatives_per_positive,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "input_format": "Path: ... [SEP] Parent: ... [SEP] Child: ...",
    }

    with open(f"{output_dir}/training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nModel saved to: {output_dir}")


class TaxonomyEdgeClassifierWithPath:
    def __init__(self, model_dir: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

    def predict_score(self, parent_path: List[str], parent: str, child: str) -> float:
        text = make_text_input(parent_path, parent, child)
        enc = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=192,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[0]

        return float(probs[1].item())


def main():
    parser = argparse.ArgumentParser(description="Train a path-aware taxonomy edge classifier")
    parser.add_argument("taxonomy", help="Path to taxonomy JSON")
    parser.add_argument("--model-name", default="distilroberta-base")
    parser.add_argument("--output-dir", default="taxonomy_edge_classifier_with_path")
    parser.add_argument("--negatives-per-positive", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)

    args = parser.parse_args()

    train_model(
        taxonomy_path=args.taxonomy,
        model_name=args.model_name,
        output_dir=args.output_dir,
        negatives_per_positive=args.negatives_per_positive,
        test_size=args.test_size,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()