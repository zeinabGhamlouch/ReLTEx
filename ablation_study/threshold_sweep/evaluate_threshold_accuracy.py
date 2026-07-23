#!/usr/bin/env python3
import json
import argparse
import os
import glob
import csv
import re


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


def get_predicted_children_from_expanded_tree(expanded_tree, parent_path):
    node = find_node_by_path(expanded_tree, parent_path)

    if node is None:
        return []

    return [
        child.get("name", "")
        for child in node.get("children", [])
    ]


def parse_validator_threshold(file_path):
    base = os.path.basename(file_path)
    name = base.replace("expanded_", "").replace(".json", "")

    match = re.search(r"_t([0-9p]+)$", name)

    if not match:
        return name, None

    threshold = float(match.group(1).replace("p", "."))
    validator = name[:match.start()]

    return validator, threshold


def compute_accuracy(hidden_test, gold_tree, expanded_tree):
    total = 0
    hits = 0
    missing = []
    details = []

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

        predicted = get_predicted_children_from_expanded_tree(
            expanded_tree,
            parent_path,
        )

        predicted_norm = {norm(x) for x in predicted}
        hit = norm(term) in predicted_norm

        total += 1
        hits += int(hit)

        details.append({
            "term": term,
            "gold_parent": gold_parent,
            "parent_path": parent_path,
            "predicted_children": predicted,
            "hit": hit,
        })

    score = hits / total if total > 0 else 0.0

    return {
        "metric": "Accuracy / Recall@K",
        "num_cases": total,
        "num_hits": hits,
        "score": score,
        "missing_cases": missing,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("hidden_test_jsonl")
    parser.add_argument("gold_tree_json")
    parser.add_argument("threshold_dir")
    parser.add_argument(
        "--output_dir",
        default="threshold_accuracy_results",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    hidden_test = load_jsonl(args.hidden_test_jsonl)
    gold_tree = load_json(args.gold_tree_json)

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

        result = compute_accuracy(
            hidden_test=hidden_test,
            gold_tree=gold_tree,
            expanded_tree=expanded_tree,
        )

        row = {
            "validator": validator,
            "threshold": threshold,
            "num_cases": result["num_cases"],
            "num_hits": result["num_hits"],
            "accuracy_recall_at_k": result["score"],
            "file": file_path,
        }

        summary.append(row)

        threshold_str = str(threshold).replace(".", "p")
        detail_path = os.path.join(
            args.output_dir,
            f"accuracy_{validator}_t{threshold_str}.json",
        )

        with open(detail_path, "w", encoding="utf-8") as f:
            json.dump({
                **row,
                "missing_cases": result["missing_cases"],
                "details": result["details"],
            }, f, indent=2, ensure_ascii=False)

        print(
            f"{validator} | threshold={threshold} | "
            f"hits={result['num_hits']}/{result['num_cases']} | "
            f"score={result['score']:.4f}"
        )

    summary_json = os.path.join(args.output_dir, "threshold_accuracy_summary.json")
    summary_csv = os.path.join(args.output_dir, "threshold_accuracy_summary.csv")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "validator",
                "threshold",
                "num_cases",
                "num_hits",
                "accuracy_recall_at_k",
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