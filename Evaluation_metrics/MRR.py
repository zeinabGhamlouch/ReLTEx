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


def get_score(cand_log, validator):
    if validator == "raw":
        return 1.0
    elif validator == "semantic_v1":
        return cand_log["semantic_v1_parent_only"]["score"]
    elif validator == "semantic_v2":
        return cand_log["semantic_v2_contextual"]["score"]
    elif validator == "judge":
        return cand_log["llm_judge"]["confidence"]
    elif validator == "classifier":
        return cand_log["classifier_with_path"]["score"]
    else:
        raise ValueError(f"Unknown validator: {validator}")


def get_is_accepted(cand_log, validator):
    if validator == "raw":
        return cand_log["raw"]["accepted"]
    elif validator == "semantic_v1":
        return cand_log["semantic_v1_parent_only"]["accepted"]
    elif validator == "semantic_v2":
        return cand_log["semantic_v2_contextual"]["accepted"]
    elif validator == "judge":
        return cand_log["llm_judge"]["accepted"]
    elif validator == "classifier":
        return cand_log["classifier_with_path"]["accepted"]
    else:
        raise ValueError(f"Unknown validator: {validator}")


def compute_mrr(hidden_test, gold_tree, log_data, validator, accepted_only=False):
    log_index = build_log_index(log_data)

    total = 0
    reciprocal_sum = 0.0
    found_reciprocal_sum = 0.0
    found_count = 0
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

        scored = []
        for cand_log in entry.get("candidate_logs", []):
            if accepted_only and not get_is_accepted(cand_log, validator):
                continue

            cand = cand_log["candidate"]
            score = get_score(cand_log, validator)
            scored.append((cand, score))

        ranked = [x[0] for x in sorted(scored, key=lambda z: z[1], reverse=True)]
        ranked_norm = [norm(x) for x in ranked]

        if norm(term) in ranked_norm:
            rank = ranked_norm.index(norm(term)) + 1
            rr = 1.0 / rank
            found = True
            found_count += 1
            found_reciprocal_sum += rr
        else:
            rank = None
            rr = 0.0
            found = False

        total += 1
        reciprocal_sum += rr

        details.append({
            "term": term,
            "gold_parent": gold_parent,
            "parent_path": parent_path,
            "ranked_predictions": ranked,
            "found_in_ranked_candidates": found,
            "rank": rank,
            "reciprocal_rank": rr
        })

    overall_mrr = reciprocal_sum / total if total > 0 else 0.0
    found_only_mrr = found_reciprocal_sum / found_count if found_count > 0 else 0.0
    found_rate = found_count / total if total > 0 else 0.0

    return {
        "metric": "MRR",
        "validator": validator,
        "accepted_only": accepted_only,
        "num_cases": total,
        "num_found": found_count,
        "found_rate": found_rate,
        "overall_mrr": overall_mrr,
        "found_only_mrr": found_only_mrr,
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
    parser.add_argument(
        "--accepted-only",
        action="store_true",
        help="If set, compute MRR only over candidates accepted by the chosen validator."
    )
    parser.add_argument("--output_json", default="mrr_results.json")
    args = parser.parse_args()

    hidden_test = load_jsonl(args.hidden_test_jsonl)
    gold_tree = load_json(args.gold_tree_json)
    log_data = load_json(args.shared_log_json)

    result = compute_mrr(
        hidden_test,
        gold_tree,
        log_data,
        args.validator,
        accepted_only=args.accepted_only,
    )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    label = f"{args.validator}"
    if args.accepted_only:
        label += " | accepted-only"

    print(f"MRR ({label})")
    print(f"Cases evaluated: {result['num_cases']}")
    print(f"Found in ranked candidates: {result['num_found']} ({result['found_rate']:.4f})")
    print(f"Overall MRR: {result['overall_mrr']:.4f}")
    print(f"Found-only MRR: {result['found_only_mrr']:.4f}")
    print(f"Saved to: {args.output_json}")


if __name__ == "__main__":
    main()