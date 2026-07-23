#!/usr/bin/env python3
import json
import argparse
import os
import glob
import csv
import re
import numpy as np
from sentence_transformers import SentenceTransformer


def norm(x):
    return x.strip().lower() if isinstance(x, str) else ""


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def find_parent_paths_for_term(root, gold_parent, term):
    matches = []

    def dfs(node, path):
        children = node.get("children", [])
        child_names = [c["name"] for c in children]

        if norm(node["name"]) == norm(gold_parent):
            if any(norm(cn) == norm(term) for cn in child_names):
                matches.append(path + [node["name"]])

        for child in children:
            dfs(child, path + [node["name"]])

    dfs(root, [])
    return matches


def find_node_by_path(tree, path):
    if not path:
        return None

    if norm(tree.get("name", "")) != norm(path[0]):
        return None

    current = tree

    for target_name in path[1:]:
        found = None
        for child in current.get("children", []):
            if norm(child.get("name", "")) == norm(target_name):
                found = child
                break

        if found is None:
            return None

        current = found

    return current


def get_predictions_from_expanded_tree(expanded_tree, parent_path):
    node = find_node_by_path(expanded_tree, parent_path)
    if node is None:
        return []

    return [child.get("name", "") for child in node.get("children", [])]


def parse_validator_threshold(file_path):
    base = os.path.basename(file_path)
    name = base.replace("expanded_", "").replace(".json", "")

    match = re.search(r"_t([0-9p]+)$", name)

    if not match:
        return name, None

    threshold = float(match.group(1).replace("p", "."))
    validator = name[:match.start()]

    return validator, threshold


def compute_softrecall(
    hidden_test,
    gold_tree,
    expanded_tree,
    model,
    soft_threshold=0.85,
):
    total = 0
    soft_hits = 0
    missing = []
    details = []
    emb_cache = {}

    def get_emb(texts):
        texts = [t for t in texts if isinstance(t, str) and t.strip()]
        uncached = [t for t in texts if t not in emb_cache]

        if uncached:
            vecs = model.encode(
                uncached,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            for t, v in zip(uncached, vecs):
                emb_cache[t] = v

        return np.stack([emb_cache[t] for t in texts], axis=0)

    for item in hidden_test:
        term = item["term"]
        gold_parent = item["gold_parent"]

        parent_paths = find_parent_paths_for_term(
            gold_tree,
            gold_parent,
            term,
        )

        if not parent_paths:
            missing.append({
                "term": term,
                "gold_parent": gold_parent,
                "reason": "parent path not found in gold tree",
            })
            continue

        parent_path = parent_paths[0]

        predictions = get_predictions_from_expanded_tree(
            expanded_tree,
            parent_path,
        )

        total += 1

        if not predictions:
            details.append({
                "term": term,
                "gold_parent": gold_parent,
                "parent_path": parent_path,
                "predicted_children": [],
                "soft_hit": False,
                "best_semantic_match_prediction": None,
                "best_semantic_match_score": 0.0,
            })
            continue

        gold_emb = get_emb([term])[0]
        pred_embs = get_emb(predictions)

        sims = pred_embs @ gold_emb
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_prediction = predictions[best_idx]

        soft_hit = best_score >= soft_threshold
        soft_hits += int(soft_hit)

        details.append({
            "term": term,
            "gold_parent": gold_parent,
            "parent_path": parent_path,
            "predicted_children": predictions,
            "soft_hit": soft_hit,
            "best_semantic_match_prediction": best_prediction,
            "best_semantic_match_score": best_score,
        })

    return {
        "metric": "SoftRecall@K",
        "num_cases": total,
        "num_soft_hits": soft_hits,
        "score": soft_hits / total if total > 0 else 0.0,
        "missing_cases": missing,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("hidden_test_jsonl")
    parser.add_argument("gold_tree_json")
    parser.add_argument("threshold_dir")

    parser.add_argument("--embedding_model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--soft_threshold", type=float, default=0.85)
    parser.add_argument("--output_dir", default="threshold_softrecall_results")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    hidden_test = load_jsonl(args.hidden_test_jsonl)
    gold_tree = load_json(args.gold_tree_json)

    model = SentenceTransformer(args.embedding_model)

    threshold_files = sorted(
        glob.glob(os.path.join(args.threshold_dir, "expanded_*.json"))
    )

    if not threshold_files:
        raise FileNotFoundError(
            f"No expanded_*.json files found in {args.threshold_dir}"
        )

    summary = []

    for file_path in threshold_files:
        validator, threshold = parse_validator_threshold(file_path)
        expanded_tree = load_json(file_path)

        result = compute_softrecall(
            hidden_test=hidden_test,
            gold_tree=gold_tree,
            expanded_tree=expanded_tree,
            model=model,
            soft_threshold=args.soft_threshold,
        )

        row = {
            "validator": validator,
            "threshold": threshold,
            "num_cases": result["num_cases"],
            "num_soft_hits": result["num_soft_hits"],
            "softrecall_at_k": result["score"],
            "file": file_path,
        }

        summary.append(row)

        threshold_str = str(threshold).replace(".", "p")
        detail_path = os.path.join(
            args.output_dir,
            f"softrecall_{validator}_t{threshold_str}.json",
        )

        with open(detail_path, "w", encoding="utf-8") as f:
            json.dump({
                **row,
                "soft_threshold": args.soft_threshold,
                "embedding_model": args.embedding_model,
                "missing_cases": result["missing_cases"],
                "details": result["details"],
            }, f, indent=2, ensure_ascii=False)

        print(
            f"{validator} | threshold={threshold} | "
            f"soft_hits={result['num_soft_hits']}/{result['num_cases']} | "
            f"score={result['score']:.4f}"
        )

    summary_json = os.path.join(args.output_dir, "threshold_softrecall_summary.json")
    summary_csv = os.path.join(args.output_dir, "threshold_softrecall_summary.csv")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "validator",
                "threshold",
                "num_cases",
                "num_soft_hits",
                "softrecall_at_k",
                "file",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nSaved:")
    print(summary_json)
    print(summary_csv)


if __name__ == "__main__":
    main()