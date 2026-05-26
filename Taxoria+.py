import argparse
import json
import re


def reorder_taxonomy_keys(node):
    if isinstance(node, dict):
        ordered = {}

        if "name" in node:
            ordered["name"] = node["name"]

        if "source" in node:
            ordered["source"] = node["source"]

        if "children" in node:
            ordered["children"] = [reorder_taxonomy_keys(child) for child in node["children"]]

        for key, value in node.items():
            if key not in {"name", "source", "children"}:
                ordered[key] = reorder_taxonomy_keys(value)

        return ordered

    if isinstance(node, list):
        return [reorder_taxonomy_keys(item) for item in node]

    return node


def canonicalize_name(name: str) -> str:
    if not isinstance(name, str):
        return ""

    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    name = name.replace("_", " ").replace("-", " ")
    name = name.lower()
    name = re.sub(r"[^a-z0-9\s]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def make_text_input(parent_path, parent, child):
    path_str = " > ".join(parent_path) if parent_path else parent
    return f"Path: {path_str} [SEP] Parent: {parent} [SEP] Child: {child}"


def enrich_taxonomy_with_llm(
    language_model,
    taxonomy_data,
    validator_model_dir,
    max_depth_value=3,
    classifier_threshold=0.90,
    max_score_drop=0.05,
    min_valid_children=1,
):
    from langchain_community.llms import Ollama
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch

    llm = Ollama(model=language_model)

    tokenizer = AutoTokenizer.from_pretrained(validator_model_dir)
    classifier_model = AutoModelForSequenceClassification.from_pretrained(validator_model_dir)
    classifier_model.eval()

    decision_log = []

    def predict_edge_score(parent_path, parent_name, child_name):
        text = make_text_input(parent_path, parent_name, child_name)
        enc = tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=192,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = classifier_model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[0]

        return float(probs[1].item())

    def max_depth(node):
        if not node.get("children"):
            return 1
        return 1 + max(max_depth(child) for child in node["children"])

    def merge_duplicate_nodes(existing_item, new_item):
        existing_source = existing_item.get("source")
        new_source = new_item.get("source")

        if existing_source == "original-taxonomy" and new_source != "original-taxonomy":
            kept = existing_item
            other = new_item
        elif new_source == "original-taxonomy" and existing_source != "original-taxonomy":
            kept = new_item
            other = existing_item
        else:
            kept = existing_item
            other = new_item

        kept_children = kept.get("children", [])
        other_children = other.get("children", [])
        kept["children"] = deduplicate_list(kept_children + other_children)

        return kept

    def deduplicate_list(items):
        seen = {}

        for item in items:
            canonical_name = canonicalize_name(item.get("name", ""))

            if canonical_name not in seen:
                seen[canonical_name] = item
            else:
                seen[canonical_name] = merge_duplicate_nodes(seen[canonical_name], item)

        return list(seen.values())

    def ensure_source_recursive(node, default_source="original-taxonomy"):
        if "source" not in node:
            node["source"] = default_source

        ordered_node = {}

        if "name" in node:
            ordered_node["name"] = node["name"]

        if "source" in node:
            ordered_node["source"] = node["source"]

        if "children" in node:
            ordered_node["children"] = [
                ensure_source_recursive(child, default_source)
                for child in node["children"]
            ]

        for key, value in node.items():
            if key not in {"name", "source", "children"}:
                ordered_node[key] = value

        return ordered_node

    def clean_candidate_name(name: str) -> str:
        if not isinstance(name, str):
            return ""

        name = name.strip()
        name = re.sub(r"^[\-\*\d\.\)\s]+", "", name)
        name = re.sub(r"^['\"]+|['\"]+$", "", name)

        if ">" in name:
            parts = [part.strip() for part in name.split(">") if part.strip()]
            if parts:
                name = parts[-1]

        name = re.sub(r"\s+", " ", name).strip()
        return name

    def extract(text):
        text = text.strip()
        lines = text.splitlines()
        extracted = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            categories = (
                re.findall(r"\d+\.\s(.+)", line)
                or re.findall(r"-\s*(.+)", line)
                or re.findall(r"\*\s*(.+)", line)
            )

            if categories:
                extracted.extend([clean_candidate_name(c.strip()) for c in categories])
            else:
                extracted.append(clean_candidate_name(line))

        return [x for x in extracted if x]

    def convert_names_to_children(name_list):
        children = []
        seen = set()

        for name in name_list:
            cleaned_name = clean_candidate_name(name)
            canonical = canonicalize_name(cleaned_name)

            if canonical and canonical not in seen:
                seen.add(canonical)
                children.append(
                    {
                        "name": cleaned_name,
                        "source": "llm-generated",
                        "children": [],
                    }
                )

        return children

    def find_path_to_node(tree, target_name, path=None):
        if path is None:
            path = []

        current_path = path + [tree.get("name")]

        if tree.get("name") == target_name:
            return current_path

        for child in tree.get("children", []):
            result = find_path_to_node(child, target_name, current_path)
            if result:
                return result

        return None

    def find_node_by_name(tree, target_name):
        if tree.get("name") == target_name:
            return tree

        for child in tree.get("children", []):
            result = find_node_by_name(child, target_name)
            if result:
                return result

        return None

    def find_parent_of_node(tree, target_name, parent=None):
        if tree.get("name") == target_name:
            return parent

        for child in tree.get("children", []):
            result = find_parent_of_node(child, target_name, tree)
            if result is not None:
                return result

        return None

    def get_existing_children_names(tree, target_name):
        node = find_node_by_name(tree, target_name)
        if not node:
            return []
        return [child.get("name") for child in node.get("children", [])]

    def get_sibling_names(tree, target_name):
        parent = find_parent_of_node(tree, target_name)
        if not parent:
            return []

        siblings = []
        for child in parent.get("children", []):
            if child.get("name") != target_name:
                siblings.append(child.get("name"))
        return siblings

    def build_prompt(tree, target_name):
        path = find_path_to_node(tree, target_name) or [target_name]

        existing_children = get_existing_children_names(tree, target_name)
        siblings = get_sibling_names(tree, target_name)

        path_str = " > ".join(path)
        existing_children_str = ", ".join(existing_children) if existing_children else "None"
        siblings_str = ", ".join(siblings) if siblings else "None"

        prompt = f """
You are expanding a taxonomy.

Current node: {target_name}
Parent path: {path_str}
Existing children of this node: {existing_children_str}

Task:
Suggest exactly 5 NEW suitable children of the current node.

Important:
- The new children MUST be at the SAME level of specificity as the existing children.
- Use the existing children as examples of the correct granularity.
- Each suggestion must be a child under "{target_name}".

Rules:
- Do NOT repeat any existing child.
- Do NOT suggest synonyms, rephrasings, or formatting variants.
- Do NOT suggest broader or more general concepts than the existing children.

Output format:
- Return exactly 5 names
- Each name PER line
- No numbering, no explanations, no extra text
- Do not return the path!
"""

        return prompt

    def add_children_to_node(tree, target_node, new_children):
        if tree.get("name") == target_node:
            existing = tree.get("children", [])
            tree["children"] = deduplicate_list(existing + new_children)
            return tree

        if "children" in tree:
            tree["children"] = [
                add_children_to_node(child, target_node, new_children)
                for child in tree["children"]
            ]
        return tree

    def score_children_with_classifier(parent_path, parent_name, children):
        scored_candidates = []

        for child in children:
            child_name = child["name"]

            if canonicalize_name(parent_name) == canonicalize_name(child_name):
                score = 0.0
                accepted = False
            else:
                score = predict_edge_score(parent_path, parent_name, child_name)
                accepted = score >= classifier_threshold

            scored_candidates.append(
                {
                    "name": child_name,
                    "score": float(score),
                    "accepted": bool(accepted),
                }
            )

            print(
                f"Validation for '{child_name}' under '{parent_name}' | "
                f"score={score:.4f} | accepted={accepted}"
            )

        accepted_children = [
            {
                "name": item["name"],
                "source": "llm-generated",
                "children": [],
            }
            for item in scored_candidates
            if item["accepted"]
        ]

        accepted_scores = [item["score"] for item in scored_candidates if item["accepted"]]
        avg_score = float(sum(accepted_scores) / len(accepted_scores)) if accepted_scores else None

        return accepted_children, avg_score, scored_candidates

    def traverse_and_add_children(
        tree,
        full_tree,
        current_depth=0,
        max_depth_limit=3,
        parent_avg_score=None,
    ):
        if current_depth >= max_depth_limit:
            return tree

        name = tree.get("name")
        current_avg_score = None

        if name:
            path = find_path_to_node(full_tree, name) or [name]
            existing_children = get_existing_children_names(full_tree, name)
            siblings = get_sibling_names(full_tree, name)

            prompt = build_prompt(full_tree, name)
            response = llm.invoke(prompt)
            print(f"\nLLM response for '{name}':\n{response}\n")

            raw_candidates = extract(response)
            generated_children = convert_names_to_children(raw_candidates)

            existing_children_canonical = {
                canonicalize_name(child_name) for child_name in existing_children
            }
            sibling_names_canonical = {
                canonicalize_name(sibling_name) for sibling_name in siblings
            }

            filtered_generated_children = [
                child
                for child in generated_children
                if canonicalize_name(child["name"]) not in existing_children_canonical
                and canonicalize_name(child["name"]) not in sibling_names_canonical
            ]

            accepted_children, current_avg_score, scored_candidates = score_children_with_classifier(
                path,
                name,
                filtered_generated_children,
            )

            n_valid = len(accepted_children)
            should_stop = False
            stop_reason = None

            print(
                f"Node: {name} | Valid children: {n_valid} | "
                f"Current avg classifier score: {current_avg_score}"
            )

            if accepted_children:
                tree = add_children_to_node(tree, name, accepted_children)

            if n_valid < min_valid_children:
                should_stop = True
                stop_reason = "too_few_valid_children"

            if (
                not should_stop
                and parent_avg_score is not None
                and current_avg_score is not None
            ):
                score_drop = parent_avg_score - current_avg_score
                if score_drop > max_score_drop:
                    should_stop = True
                    stop_reason = "score_drop_too_large"

            if stop_reason is None:
                stop_reason = "continue"

            decision_log.append(
                {
                    "parent": name,
                    "path": path,
                    "existing_children": existing_children,
                    "siblings": siblings,
                    "raw_llm_response": response,
                    "raw_extracted_candidates": raw_candidates,
                    "filtered_candidates": [child["name"] for child in filtered_generated_children],
                    "scored_candidates": scored_candidates,
                    "accepted_children": [child["name"] for child in accepted_children],
                    "rejected_children": [
                        item["name"] for item in scored_candidates if not item["accepted"]
                    ],
                    "avg_accepted_score": current_avg_score,
                    "num_valid_children": n_valid,
                    "stopped": should_stop,
                    "stop_reason": stop_reason,
                }
            )

            if should_stop:
                return tree

        children_snapshot = list(tree.get("children", []))

        tree["children"] = [
            traverse_and_add_children(
                child,
                full_tree,
                current_depth=current_depth + 1,
                max_depth_limit=max_depth_limit,
                parent_avg_score=(
                    current_avg_score if current_avg_score is not None else parent_avg_score
                ),
            )
            for child in children_snapshot
        ]

        return tree

    taxonomy_data = ensure_source_recursive(taxonomy_data)

    initial_depth = max_depth(taxonomy_data)
    hard_max_depth_limit = initial_depth - 1 + max_depth_value

    enriched = traverse_and_add_children(
        taxonomy_data,
        taxonomy_data,
        current_depth=0,
        max_depth_limit=hard_max_depth_limit,
        parent_avg_score=None,
    )

    return reorder_taxonomy_keys(enriched), decision_log


def main():
    parser = argparse.ArgumentParser(
        description="Enrich taxonomy using an LLM with a path-aware taxonomy-edge classifier"
    )
    parser.add_argument("input", help="Path to input taxonomy JSON")
    parser.add_argument("--model", required=True, help="Ollama model name")
    parser.add_argument("--validator-model-dir", required=True)
    parser.add_argument("-o", "--output", default="enriched_taxonomy.json")
    parser.add_argument("--log-output", default="enrichment_decisions.json")
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--max-drop", type=float, default=0.05)
    parser.add_argument("--min-valid-children", type=int, default=1)

    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    enriched, decision_log = enrich_taxonomy_with_llm(
        language_model=args.model,
        taxonomy_data=taxonomy,
        validator_model_dir=args.validator_model_dir,
        max_depth_value=args.max_depth,
        classifier_threshold=args.threshold,
        max_score_drop=args.max_drop,
        min_valid_children=args.min_valid_children,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=4, ensure_ascii=False)

    with open(args.log_output, "w", encoding="utf-8") as f:
        json.dump(decision_log, f, indent=4, ensure_ascii=False)

    print(f"\nEnriched taxonomy saved to: {args.output}")
    print(f"Decision log saved to: {args.log_output}")


if __name__ == "__main__":
    main()
