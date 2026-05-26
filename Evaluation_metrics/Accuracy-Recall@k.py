#!/usr/bin/env python3
import json
import argparse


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


def get_predictions(entry, validator):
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


def compute_accuracy(hidden_test, gold_tree, log_data, validator):
    log_index = build_log_index(log_data)

    total = 0
    hits = 0
    missing = []
    details = []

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

        predicted = get_predictions(entry, validator)
        predicted_norm = {norm(x) for x in predicted}
        hit = norm(term) in predicted_norm

        total += 1
        hits += int(hit)

        details.append({
            "term": term,
            "gold_parent": gold_parent,
            "parent_path": parent_path,
            "predicted_children": predicted,
            "hit": hit
        })

    score = hits / total if total > 0 else 0.0
    return {
        "metric": "Accuracy / Recall@k",
        "validator": validator,
        "num_cases": total,
        "num_hits": hits,
        "score": score,
        "missing_cases": missing,
        "details": details
    }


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
    parser.add_argument("--output_json", default="accuracy_results.json")
    args = parser.parse_args()

    hidden_test = load_jsonl(args.hidden_test_jsonl)
    gold_tree = load_json(args.gold_tree_json)
    log_data = load_json(args.shared_log_json)

    result = compute_accuracy(hidden_test, gold_tree, log_data, args.validator)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Accuracy / Recall@k ({args.validator}): {result['score']:.4f}")
    print(f"Cases evaluated: {result['num_cases']}")
    print(f"Hits: {result['num_hits']}")
    print(f"Saved to: {args.output_json}")


if __name__ == "__main__":
    main()