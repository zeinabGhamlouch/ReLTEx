import json
import random
import argparse
from pathlib import Path


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def get_name(node):
    return node.get("name", "").strip()


def get_children(node):
    return node.get("children", [])


def get_children_names(node):
    return [get_name(child) for child in get_children(node)]


def flatten_taxonomy(node, path=None, result=None):
    """
    Returns:
    {
        "Root > A > Parent": {
            "parent": "Parent",
            "path": ["Root", "A", "Parent"],
            "children": [...],
            "raw_children": [...]
        }
    }
    """
    if result is None:
        result = {}

    if path is None:
        path = []

    current_path = path + [get_name(node)]
    key = " > ".join(current_path)

    result[key] = {
        "parent": get_name(node),
        "path": current_path,
        "children": get_children_names(node),
        "raw_children": get_children(node)
    }

    for child in get_children(node):
        flatten_taxonomy(child, current_path, result)

    return result


def extract_generated_children(expanded_info):
    """
    Keeps only LLM-generated children.
    """
    generated = []

    for child in expanded_info.get("raw_children", []):
        if child.get("source") == "llm-generated":
            generated.append(get_name(child))

    return generated


def build_all_parent_samples(seed_taxonomy, gold_taxonomy):
    """
    Build eligible parent samples from seed + gold.

    Hidden gold children are computed as:
    children in gold taxonomy - children in seed taxonomy
    """
    seed_flat = flatten_taxonomy(seed_taxonomy)
    gold_flat = flatten_taxonomy(gold_taxonomy)

    parent_samples = []

    for parent_path, seed_info in seed_flat.items():

        # exclude root
        if len(seed_info["path"]) == 1:
            continue

        # exclude leaves in seed
        if len(seed_info["children"]) < 1:
            continue

        if parent_path not in gold_flat:
            continue

        existing_children = set(seed_info["children"])
        gold_children = set(gold_flat[parent_path]["children"])

        hidden_gold_children = sorted(list(gold_children - existing_children))

        parent_samples.append({
            "parent": seed_info["parent"],
            "path_to_parent": parent_path,
            "original_existing_children": sorted(list(existing_children)),
            "hidden_gold_children": hidden_gold_children
        })

    return parent_samples


def build_model_samples(sampled_parents, expanded_taxonomy):
    expanded_flat = flatten_taxonomy(expanded_taxonomy)

    samples = []

    for parent_info in sampled_parents:
        parent_path = parent_info["path_to_parent"]

        if parent_path in expanded_flat:
            generated_children = extract_generated_children(
                expanded_flat[parent_path]
            )
        else:
            generated_children = []

        random.shuffle(generated_children)

        samples.append({
            "parent": parent_info["parent"],
            "path_to_parent": parent_info["path_to_parent"],
            "original_existing_children": parent_info["original_existing_children"],
            "hidden_gold_children": parent_info["hidden_gold_children"],
            "generated_accepted_children": generated_children
        })

    random.shuffle(samples)
    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Taxoria+ human evaluation samples."
    )

    parser.add_argument(
        "--seed-taxonomy",
        required=True,
        help="Masked seed taxonomy used as input"
    )

    parser.add_argument(
        "--gold-taxonomy",
        required=True,
        help="Original full gold taxonomy"
    )

    parser.add_argument("--model1", required=True)
    parser.add_argument("--model2", required=True)
    parser.add_argument("--model3", required=True)
    parser.add_argument("--model4", required=True)

    parser.add_argument(
        "--sample-percentage",
        type=float,
        default=20,
        help="Percentage of eligible parent nodes to sample (e.g. 20 = 20%%)"
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="human_eval")

    args = parser.parse_args()

    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_taxonomy = load_json(args.seed_taxonomy)
    gold_taxonomy = load_json(args.gold_taxonomy)

    all_parent_samples = build_all_parent_samples(
        seed_taxonomy,
        gold_taxonomy
    )

    print(f"Eligible parent nodes: {len(all_parent_samples)}")

    if not (0 < args.sample_percentage <= 100):
        raise ValueError(
            "sample-percentage must be between 0 and 100."
        )

    sample_size = max(
        1,
        round(len(all_parent_samples) * args.sample_percentage / 100)
    )

    print(
        f"Sampling {sample_size} parents "
        f"({args.sample_percentage}% of eligible parents)"
    )

    sampled_parents = random.sample(all_parent_samples, sample_size)

    save_json(sampled_parents, output_dir / "sampled_parents.json")
    print(f"Saved sampled parents to {output_dir / 'sampled_parents.json'}")

    model_paths = {
        "model1": args.model1,
        "model2": args.model2,
        "model3": args.model3,
        "model4": args.model4,
    }

    for model_name, model_path in model_paths.items():

        expanded_taxonomy = load_json(model_path)

        samples = build_model_samples(
            sampled_parents,
            expanded_taxonomy
        )

        output_path = output_dir / f"{model_name}_samples.json"

        save_json(samples, output_path)

        print(f"Saved {len(samples)} samples to {output_path}")

    metadata = {
        "sampling": {
            "random_seed": args.seed,
            "sample_percentage": args.sample_percentage,
            "sample_size": sample_size,
            "total_eligible_parents": len(all_parent_samples),
            "constraints": [
                "exclude root node",
                "exclude leaf nodes",
                "sampled parent must have at least 1 existing child"
            ],
            "hidden_gold_children": (
                "computed as gold children minus seed children"
            )
        },
        "outputs": [
            "sampled_parents.json",
            "model1_samples.json",
            "model2_samples.json",
            "model3_samples.json",
            "model4_samples.json"
        ]
    }

    save_json(metadata, output_dir / "metadata.json")

    print(f"Saved metadata to {output_dir / 'metadata.json'}")
    print("Done.")


if __name__ == "__main__":
    main()