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


def flatten_taxonomy(root):
    parent_map = {}
    depth_map = {}
    display_name_map = {}

    def dfs(node, parent=None, depth=0):
        n = norm(node["name"])
        parent_map[n] = norm(parent) if parent else None
        depth_map[n] = depth
        display_name_map[n] = node["name"]

        for child in node.get("children", []):
            dfs(child, node["name"], depth + 1)

    dfs(root)
    return parent_map, depth_map, display_name_map


def ancestors(node_norm, parent_map):
    out = []
    cur = node_norm
    while cur is not None:
        out.append(cur)
        cur = parent_map.get(cur)
    return out


def lca(n1, n2, parent_map):
    a1 = set(ancestors(n1, parent_map))
    cur = n2
    while cur is not None:
        if cur in a1:
            return cur
        cur = parent_map.get(cur)
    return None


def wu_palmer(n1, n2, parent_map, depth_map):
    if n1 not in depth_map or n2 not in depth_map:
        return 0.0

    anc = lca(n1, n2, parent_map)
    if anc is None:
        return 0.0

    d1 = depth_map[n1]
    d2 = depth_map[n2]
    da = depth_map[anc]

    if d1 + d2 == 0:
        return 1.0

    return (2.0 * da) / (d1 + d2)


def compute_wup_attachment(hidden_test, gold_tree, log_data, validator):
    parent_map, depth_map, _ = flatten_taxonomy(gold_tree)

    total = 0
    overall_score_sum = 0.0
    found_score_sum = 0.0
    found_count = 0
    missing = []
    details = []

    for item in hidden_test:
        term = item["term"]
        gold_parent = item["gold_parent"]
        term_norm = norm(term)
        gold_parent_norm = norm(gold_parent)

        parent_paths = find_parent_paths_for_term(gold_tree, gold_parent, term)
        if not parent_paths:
            missing.append({
                "term": term,
                "gold_parent": gold_parent,
                "reason": "gold parent path for hidden term not found in gold tree"
            })
            continue

        gold_parent_path = parent_paths[0]
        gold_parent_node_norm = norm(gold_parent_path[-1])

        placements = []

        for entry in log_data:
            predictions = get_predictions(entry, validator)

            for pred in predictions:
                if norm(pred) != term_norm:
                    continue

                predicted_parent_path = entry.get("parent_path", [])
                if not predicted_parent_path:
                    continue

                predicted_parent_node_norm = norm(predicted_parent_path[-1])

                if (
                    predicted_parent_node_norm in depth_map
                    and gold_parent_node_norm in depth_map
                ):
                    score = wu_palmer(
                        predicted_parent_node_norm,
                        gold_parent_node_norm,
                        parent_map,
                        depth_map
                    )
                else:
                    score = 0.0

                placements.append({
                    "predicted_parent_path": predicted_parent_path,
                    "predicted_parent": predicted_parent_path[-1],
                    "gold_parent_path": gold_parent_path,
                    "gold_parent": gold_parent,
                    "wup_parent_score": score,
                    "exact_correct_parent": predicted_parent_node_norm == gold_parent_norm
                })

        total += 1

        if not placements:
            details.append({
                "term": term,
                "gold_parent": gold_parent,
                "gold_parent_path": gold_parent_path,
                "found_anywhere_in_accepted_predictions": False,
                "placements_found": [],
                "best_wup_score": 0.0,
                "best_match": None
            })
            continue

        found_count += 1

        best_match = max(placements, key=lambda x: x["wup_parent_score"])
        best_score = best_match["wup_parent_score"]

        overall_score_sum += best_score
        found_score_sum += best_score

        details.append({
            "term": term,
            "gold_parent": gold_parent,
            "gold_parent_path": gold_parent_path,
            "found_anywhere_in_accepted_predictions": True,
            "placements_found": placements,
            "best_wup_score": best_score,
            "best_match": best_match
        })

    overall_score = overall_score_sum / total if total > 0 else 0.0
    found_only_score = found_score_sum / found_count if found_count > 0 else 0.0
    found_rate = found_count / total if total > 0 else 0.0

    return {
        "metric": "Wu & Palmer (attachment-based, exact node match anywhere among accepted generated nodes)",
        "validator": validator,
        "num_cases": total,
        "num_found": found_count,
        "found_rate": found_rate,
        "overall_score": overall_score,
        "found_only_score": found_only_score,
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
    parser.add_argument("--output_json", default="wup_attachment_results.json")
    args = parser.parse_args()

    hidden_test = load_jsonl(args.hidden_test_jsonl)
    gold_tree = load_json(args.gold_tree_json)
    log_data = load_json(args.shared_log_json)

    result = compute_wup_attachment(
        hidden_test,
        gold_tree,
        log_data,
        args.validator
    )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Wu & Palmer attachment-based ({args.validator})")
    print(f"Cases evaluated: {result['num_cases']}")
    print(f"Found anywhere among accepted generated nodes: {result['num_found']} ({result['found_rate']:.4f})")
    print(f"Overall Wu&P: {result['overall_score']:.4f}")
    print(f"Found-only Wu&P: {result['found_only_score']:.4f}")
    print(f"Saved to: {args.output_json}")


if __name__ == "__main__":
    main()