#!/usr/bin/env python3
import json
import argparse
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


def build_log_index(log_data):
    return {
        tuple(entry["parent_path"]): entry
        for entry in log_data
    }


def get_predictions(entry, validator, prediction_mode="accepted"):
    if prediction_mode == "accepted":
        if validator == "raw":
            return entry.get("raw_accepted_children", [])
        elif validator == "semantic_v1":
            return entry.get("semantic_v1_accepted_children", [])
        elif validator == "semantic_v2":
            return entry.get("semantic_v2_accepted_children", [])
        elif validator == "judge":
            return entry.get("judge_accepted_children", [])
        elif validator == "classifier":
            return entry.get("classifier_accepted_children", [])
        else:
            raise ValueError(f"Unknown validator: {validator}")

    elif prediction_mode == "all_generated":
        return entry.get("filtered_candidates", [])

    else:
        raise ValueError(f"Unknown prediction_mode: {prediction_mode}")


def compute_softrecall_k(
    hidden_test,
    gold_tree,
    log_data,
    validator,
    embedding_model,
    soft_threshold=0.85,
    prediction_mode="accepted"
):
    log_index = build_log_index(log_data)
    model = SentenceTransformer(embedding_model)

    total = 0
    soft_hits = 0
    missing = []
    details = []

    emb_cache = {}

    def get_emb(texts):
        uncached = [t for t in texts if t not in emb_cache]
        if uncached:
            vecs = model.encode(
                uncached,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            for t, v in zip(uncached, vecs):
                emb_cache[t] = v
        return np.stack([emb_cache[t] for t in texts], axis=0)

    for item in hidden_test:
        term = item["term"]
        gold_parent = item["gold_parent"]

        parent_paths = find_parent_paths_for_term(gold_tree, gold_parent, term)
        if not parent_paths:
            missing.append({
                "term": term,
                "gold_parent": gold_parent,
                "reason": "parent path not found in gold tree"
            })
            continue

        parent_path = parent_paths[0]
        entry = log_index.get(tuple(parent_path))
        if entry is None:
            missing.append({
                "term": term,
                "gold_parent": gold_parent,
                "resolved_parent_path": parent_path,
                "reason": "parent path not found in shared generation log"
            })
            continue

        predictions = get_predictions(entry, validator, prediction_mode=prediction_mode)

        total += 1

        if not predictions:
            details.append({
                "term": term,
                "gold_parent": gold_parent,
                "parent_path": parent_path,
                "predicted_children": [],
                "soft_hit": False,
                "best_semantic_match_prediction": None,
                "best_semantic_match_score": 0.0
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
            "best_semantic_match_score": best_score
        })

    result = {
        "metric": "SoftRecall@k",
        "validator": validator,
        "prediction_mode": prediction_mode,
        "embedding_model": embedding_model,
        "soft_threshold": soft_threshold,
        "num_cases": total,
        "num_soft_hits": soft_hits,
        "score": soft_hits / total if total > 0 else 0.0,
        "missing_cases": missing,
        "details": details
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hidden_test_jsonl")
    parser.add_argument("gold_tree_json")
    parser.add_argument("shared_log_json")
    parser.add_argument(
        "--validator",
        required=True,
        choices=["raw", "semantic_v1", "semantic_v2", "judge", "classifier"]
    )
    parser.add_argument("--embedding_model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--soft_threshold", type=float, default=0.85)
    parser.add_argument(
        "--prediction_mode",
        choices=["accepted", "all_generated"],
        default="accepted",
        help="Use validator-accepted children or all filtered generated candidates"
    )
    parser.add_argument("--output_json", default="softrecall_k_results.json")
    args = parser.parse_args()

    hidden_test = load_jsonl(args.hidden_test_jsonl)
    gold_tree = load_json(args.gold_tree_json)
    log_data = load_json(args.shared_log_json)

    result = compute_softrecall_k(
        hidden_test=hidden_test,
        gold_tree=gold_tree,
        log_data=log_data,
        validator=args.validator,
        embedding_model=args.embedding_model,
        soft_threshold=args.soft_threshold,
        prediction_mode=args.prediction_mode
    )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Metric: {result['metric']}")
    print(f"Validator: {result['validator']}")
    print(f"Prediction mode: {result['prediction_mode']}")
    print(f"Embedding model: {result['embedding_model']}")
    print(f"Threshold: {result['soft_threshold']}")
    print(f"Cases evaluated: {result['num_cases']}")
    print(f"Soft hits: {result['num_soft_hits']}")
    print(f"SoftRecall@k: {result['score']:.4f}")
    print(f"Saved to: {args.output_json}")


if __name__ == "__main__":
    main()