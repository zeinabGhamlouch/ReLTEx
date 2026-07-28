import copy
import json
import os
import re
import requests

# =========================
# CONFIG — EDIT THESE
# =========================
# INPUT_PATH = "science_wordnet_en_seed_tree.json"
INPUT_PATH = "data/environment_eurovoc_en_seed_tree.json"
GENERATOR_MODEL = "mistral:7b"
JUDGE_MODEL = "llama3.2"
VALIDATOR_MODEL_DIR = "models/taxonomy_classifier_path_env_clean "
OUTPUT_DIR = "ablation_study/context_validator_ablation_outputs"

PROMPT_VARIANTS_TO_RUN = ["local", "parent_subtree", "full_taxonomy"]
NUM_CHILDREN = 5

SEMANTIC_V1_THRESHOLD = 0.83
SEMANTIC_V2_THRESHOLD = 0.83
SEMANTIC_V2_PARENT_WEIGHT = 0.4
SEMANTIC_V2_CHILD_WEIGHT = 0.6

JUDGE_CONFIDENCE_THRESHOLD = 0.0
CLASSIFIER_THRESHOLD = 0.90
PROCESS_ROOT = False


def call_ollama(prompt, model_name, ollama_url="http://127.0.0.1:11434"):
    response = requests.post(
        f"{ollama_url}/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["response"].strip()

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


def extract_candidate_names(text):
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
            children.append({
                "name": cleaned_name,
                "source": "llm-generated",
                "children": [],
            })

    return children


def find_node_by_path(tree, path):
    if not path:
        return None

    if tree.get("name") != path[0]:
        return None

    current = tree
    for target_name in path[1:]:
        found = None
        for child in current.get("children", []):
            if child.get("name") == target_name:
                found = child
                break
        if found is None:
            return None
        current = found

    return current


def get_existing_children_names_by_path(tree, path):
    node = find_node_by_path(tree, path)
    if not node:
        return []
    return [child.get("name") for child in node.get("children", [])]


def get_sibling_names_by_path(tree, path):
    if len(path) <= 1:
        return []

    parent_path = path[:-1]
    target_name = path[-1]
    parent_node = find_node_by_path(tree, parent_path)
    if not parent_node:
        return []

    return [
        child.get("name")
        for child in parent_node.get("children", [])
        if child.get("name") != target_name
    ]


def iter_seed_node_paths(tree, current_path=None):
    if current_path is None:
        current_path = []

    node_name = tree.get("name")
    path = current_path + [node_name]
    yield path

    for child in tree.get("children", []):
        yield from iter_seed_node_paths(child, path)


def get_parent_subtree(seed_tree, target_path):
    if len(target_path) <= 1:
        return None
    parent_path = target_path[:-1]
    parent_node = find_node_by_path(seed_tree, parent_path)
    if parent_node is None:
        return None
    return reorder_taxonomy_keys(copy.deepcopy(parent_node))


def taxonomy_to_compact_json_text(tree_obj):
    if tree_obj is None:
        return "None"
    return json.dumps(tree_obj, ensure_ascii=False, indent=2)


def build_local_prompt(target_name, path_str, existing_children_str, num_children=3):
    return f"""
You are expanding a taxonomy.

Current node: {target_name}
Parent path: {path_str}
Existing children of this node: {existing_children_str}

Task:
Suggest exactly {num_children} NEW suitable children of the current node.

Important:
- The new children MUST be at the SAME level of specificity as the existing children.
- Use the existing children as examples of the correct granularity.
- Each suggestion must be a child under "{target_name}".

Rules:
- Do NOT repeat any existing child.
- Do NOT suggest synonyms, rephrasings, or formatting variants.
- Do NOT suggest broader or more general concepts than the existing children.

Output format:
- Return exactly {num_children} names
- Each name PER line
- No numbering, no explanations, no extra text
- Do not return the path!
""".strip()


def build_parent_subtree_prompt(target_name, path_str, parent_subtree_text, num_children=5):
    return f"""
You are expanding a taxonomy.

Current node: {target_name}
Parent path: {path_str}

Context:
Below is the subtree rooted at the parent of the current node. Use it to infer the correct granularity and nearby taxonomy structure.

{parent_subtree_text}

Task:
Suggest exactly {num_children} NEW suitable children of the current node.

Important:
- The new children MUST be at the SAME level of specificity as the existing children of the current node in the subtree.
- Use the subtree only as context for the correct granularity.
- Each suggestion must be a child under "{target_name}".

Rules:
- Do NOT repeat any existing child.
- Do NOT suggest synonyms, rephrasings, or formatting variants.
- Do NOT suggest broader or more general concepts than the existing children.
- Do NOT suggest sibling nodes of "{target_name}".

Output format:
- Return exactly {num_children} names
- Each name PER line
- No numbering, no explanations, no extra text
- Do not return the path!
""".strip()


def build_full_taxonomy_prompt(target_name, path_str, full_taxonomy_text, num_children=5):
    return f"""
You are expanding a taxonomy.

Current node: {target_name}
Parent path: {path_str}

Context:
Below is the full seed taxonomy. Use it to infer the global structure, correct granularity, and avoid duplicates.

{full_taxonomy_text}

Task:
Suggest exactly {num_children} NEW suitable children of the current node.

Important:
- The new children MUST be at the SAME level of specificity as the existing children of the current node in the taxonomy.
- Use the full taxonomy only as context for structure and granularity.
- Each suggestion must be a child under "{target_name}".

Rules:
- Do NOT repeat any existing child.
- Do NOT suggest synonyms, rephrasings, or formatting variants.
- Do NOT suggest broader or more general concepts than the existing children.
- Do NOT suggest nodes that already appear elsewhere in the taxonomy.

Output format:
- Return exactly {num_children} names
- Each name PER line
- No numbering, no explanations, no extra text
- Do not return the path!
""".strip()

def build_generation_prompt_from_seed(seed_tree, target_path, prompt_variant="local", num_children=5):
    target_name = target_path[-1]
    path_str = " > ".join(target_path)

    if prompt_variant == "local":
        existing_children = get_existing_children_names_by_path(seed_tree, target_path)
        existing_children_str = ", ".join(existing_children) if existing_children else "None"

        return build_local_prompt(
            target_name=target_name,
            path_str=path_str,
            existing_children_str=existing_children_str,
            num_children=num_children,
        )

    elif prompt_variant == "parent_subtree":
        parent_subtree = get_parent_subtree(seed_tree, target_path)
        parent_subtree_text = taxonomy_to_compact_json_text(parent_subtree)

        return build_parent_subtree_prompt(
            target_name=target_name,
            path_str=path_str,
            parent_subtree_text=parent_subtree_text,
            num_children=num_children,
        )

    elif prompt_variant == "full_taxonomy":
        full_taxonomy_text = taxonomy_to_compact_json_text(
            reorder_taxonomy_keys(copy.deepcopy(seed_tree))
        )

        return build_full_taxonomy_prompt(
            target_name=target_name,
            path_str=path_str,
            full_taxonomy_text=full_taxonomy_text,
            num_children=num_children,
        )

    else:
        raise ValueError(
            f"Unknown prompt_variant: {prompt_variant}. "
            "Use 'local', 'parent_subtree', or 'full_taxonomy'."
        )


def add_children_to_node_by_path(tree, target_path, new_children):
    node = find_node_by_path(tree, target_path)
    if node is None:
        return tree

    existing = node.get("children", [])
    node["children"] = deduplicate_list(existing + new_children)
    return tree


def calculate_cosine_similarity(embed_model, np_module, text1, text2):
    vec1 = embed_model.get_text_embedding(text1)
    vec2 = embed_model.get_text_embedding(text2)

    denom = np_module.linalg.norm(vec1) * np_module.linalg.norm(vec2)
    if denom == 0:
        return 0.0

    return float(np_module.dot(vec1, vec2) / denom)


def build_parent_context_text(path, parent_name):
    path_str = " > ".join(path) if path else parent_name
    return f"Path: {path_str} | Parent: {parent_name}"


def calculate_semantic_v1_score(embed_model, np_module, parent_name, candidate_name):
    return calculate_cosine_similarity(embed_model, np_module, parent_name, candidate_name)


def calculate_semantic_v2_score(
    embed_model,
    np_module,
    path,
    parent_name,
    candidate_name,
    existing_children,
    parent_weight=0.4,
    child_weight=0.6,
):
    parent_context = build_parent_context_text(path, parent_name)

    parent_score = calculate_cosine_similarity(
        embed_model,
        np_module,
        parent_context,
        candidate_name,
    )

    child_scores = []
    for existing_child in existing_children:
        s = calculate_cosine_similarity(
            embed_model,
            np_module,
            existing_child,
            candidate_name,
        )
        child_scores.append(s)

    max_child_score = max(child_scores) if child_scores else 0.0
    avg_child_score = float(sum(child_scores) / len(child_scores)) if child_scores else 0.0

    final_score = (parent_weight * parent_score) + (child_weight * max_child_score)

    return {
        "final_score": final_score,
        "parent_score": parent_score,
        "max_child_score": max_child_score,
        "avg_child_score": avg_child_score,
        "child_scores": child_scores,
    }


def safe_json_extract(text):
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "accept": False,
        "is_type_of_parent": False,
        "is_redundant": False,
        "confidence": 0.0,
        "reason": f"Could not parse validator output: {text[:200]}",
    }


def lexical_candidate_prefilter(candidate_name):
    candidate_name = (candidate_name or "").strip()

    if not candidate_name:
        return False, "Empty candidate name."

    if ">" in candidate_name:
        return False, "Rejected because the candidate looks like a path, not a class label."

    return True, ""


def build_llm_judge_prompt(parent_name, candidate_name, path, existing_children):
    path_str = " > ".join(path) if path else parent_name
    existing_children_str = ", ".join(existing_children) if existing_children else "None"

    prompt = f"""
You are validating a taxonomy expansion candidate.

Parent path: {path_str}
Parent class: {parent_name}
Existing children of the parent: {existing_children_str}
Candidate child: {candidate_name}

Task:
Decide whether the candidate should be accepted as a reasonable NEW child category under the parent in this taxonomy.

Guidelines:
1. Accept the candidate if it is primarily a meaningful type/category of the parent.
2. Reject the candidate if it is redundant with an existing child.
3. Reject the candidate if it is only loosely related to the parent.

Return ONLY valid JSON with exactly these fields:
{{
  "accept": true or false,
  "is_type_of_parent": true or false,
  "is_redundant": true or false,
  "confidence": number between 0 and 1,
  "reason": "short explanation"
}}
""".strip()

    return prompt


def make_classifier_text_input(parent_path, parent, child):
    path_str = " > ".join(parent_path) if parent_path else parent
    return f"Path: {path_str} [SEP] Parent: {parent} [SEP] Child: {child}"


def run_shared_generation_multi_validator_eval(
    input_path=INPUT_PATH,
    validator_model_dir=VALIDATOR_MODEL_DIR,
    output_dir=OUTPUT_DIR,
    prompt_variant=PROMPT_VARIANT,
    num_children=NUM_CHILDREN,
    semantic_v1_threshold=SEMANTIC_V1_THRESHOLD,
    semantic_v2_threshold=SEMANTIC_V2_THRESHOLD,
    semantic_v2_parent_weight=SEMANTIC_V2_PARENT_WEIGHT,
    semantic_v2_child_weight=SEMANTIC_V2_CHILD_WEIGHT,
    judge_confidence_threshold=JUDGE_CONFIDENCE_THRESHOLD,
    classifier_threshold=CLASSIFIER_THRESHOLD,
    process_root=PROCESS_ROOT,
):
    variant_output_dir = os.path.join(output_dir, prompt_variant)
    os.makedirs(variant_output_dir, exist_ok=True)

    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    import numpy as np


    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")

    tokenizer = AutoTokenizer.from_pretrained(validator_model_dir)
    classifier_model = AutoModelForSequenceClassification.from_pretrained(validator_model_dir)
    classifier_model.eval()

    with open(input_path, "r", encoding="utf-8") as f:
        seed_taxonomy = json.load(f)

    seed_taxonomy = ensure_source_recursive(seed_taxonomy)

    raw_output = copy.deepcopy(seed_taxonomy)
    semantic_v1_output = copy.deepcopy(seed_taxonomy)
    semantic_v2_output = copy.deepcopy(seed_taxonomy)
    judge_output = copy.deepcopy(seed_taxonomy)
    classifier_output = copy.deepcopy(seed_taxonomy)

    full_log = []

    seed_paths = list(iter_seed_node_paths(seed_taxonomy))
    if not process_root and seed_paths:
        seed_paths = seed_paths[1:]

    for path in seed_paths:
        parent_name = path[-1]

        prompt = build_generation_prompt_from_seed(
            seed_tree=seed_taxonomy,
            target_path=path,
            prompt_variant=prompt_variant,
            num_children=num_children,
        )
        raw_generation = call_ollama(
            prompt,
            GENERATOR_MODEL,
        )

        raw_candidates = extract_candidate_names(raw_generation)
        generated_children = convert_names_to_children(raw_candidates)

        seed_existing_children = get_existing_children_names_by_path(seed_taxonomy, path)
        seed_siblings = get_sibling_names_by_path(seed_taxonomy, path)

        existing_children_canonical = {
            canonicalize_name(x) for x in seed_existing_children
        }
        sibling_names_canonical = {
            canonicalize_name(x) for x in seed_siblings
        }
        parent_name_canonical = canonicalize_name(parent_name)

        filtered_candidates = []
        prefilter_rejections = []

        for child in generated_children:
            candidate_name = child["name"]
            child_canonical = canonicalize_name(candidate_name)

            is_valid_label, prefilter_reason = lexical_candidate_prefilter(candidate_name)
            if not is_valid_label:
                prefilter_rejections.append({
                    "candidate": candidate_name,
                    "reason": prefilter_reason,
                })
                continue

            if child_canonical == parent_name_canonical:
                prefilter_rejections.append({
                    "candidate": candidate_name,
                    "reason": "Rejected because candidate is identical to the parent.",
                })
                continue

            if child_canonical in existing_children_canonical:
                prefilter_rejections.append({
                    "candidate": candidate_name,
                    "reason": "Rejected because candidate already exists as a child in the seed taxonomy.",
                })
                continue

            if child_canonical in sibling_names_canonical:
                prefilter_rejections.append({
                    "candidate": candidate_name,
                    "reason": "Rejected because candidate duplicates a sibling of the current node.",
                })
                continue

            filtered_candidates.append(child)

        raw_accepted = [copy.deepcopy(child) for child in filtered_candidates]

        semantic_v1_accepted = []
        semantic_v1_scores = []

        semantic_v2_accepted = []
        semantic_v2_scores = []

        judge_accepted = []
        judge_scores = []

        classifier_accepted = []
        classifier_scores = []

        candidate_logs = []

        for child in filtered_candidates:
            candidate_name = child["name"]

            # -------------------------
            # RAW
            # -------------------------
            raw_accept = True

            # -------------------------
            # Semantic V1: original parent-only cosine
            # -------------------------
            semantic_v1_score = calculate_semantic_v1_score(
                embed_model=embed_model,
                np_module=np,
                parent_name=parent_name,
                candidate_name=candidate_name,
            )
            semantic_v1_accept = semantic_v1_score >= semantic_v1_threshold

            if semantic_v1_accept:
                semantic_v1_accepted.append(copy.deepcopy(child))
                semantic_v1_scores.append(semantic_v1_score)

            # -------------------------
            # Semantic V2: contextual semantic validator
            # -------------------------
            semantic_v2_details = calculate_semantic_v2_score(
                embed_model=embed_model,
                np_module=np,
                path=path,
                parent_name=parent_name,
                candidate_name=candidate_name,
                existing_children=seed_existing_children,
                parent_weight=semantic_v2_parent_weight,
                child_weight=semantic_v2_child_weight,
            )
            semantic_v2_score = semantic_v2_details["final_score"]
            semantic_v2_accept = semantic_v2_score >= semantic_v2_threshold

            if semantic_v2_accept:
                semantic_v2_accepted.append(copy.deepcopy(child))
                semantic_v2_scores.append(semantic_v2_score)

            # -------------------------
            # LLM judge
            # -------------------------
            judge_prompt = build_llm_judge_prompt(
                parent_name=parent_name,
                candidate_name=candidate_name,
                path=path,
                existing_children=seed_existing_children,
            )
            judge_raw_response = call_ollama(
                judge_prompt,
                JUDGE_MODEL,
            )
            judge_result = safe_json_extract(judge_raw_response)

            judge_result.setdefault("accept", False)
            judge_result.setdefault("is_type_of_parent", False)
            judge_result.setdefault("is_redundant", False)
            judge_result.setdefault("confidence", 0.0)
            judge_result.setdefault("reason", "")

            try:
                judge_result["confidence"] = float(judge_result["confidence"])
            except Exception:
                judge_result["confidence"] = 0.0

            judge_result["accept"] = bool(judge_result["accept"])
            judge_result["is_type_of_parent"] = bool(judge_result["is_type_of_parent"])
            judge_result["is_redundant"] = bool(judge_result["is_redundant"])

            judge_result["final_accept"] = (
                judge_result["accept"]
                and judge_result["is_type_of_parent"]
                and not judge_result["is_redundant"]
                and judge_result["confidence"] >= judge_confidence_threshold
            )
            judge_result["raw_response"] = judge_raw_response

            if judge_result["final_accept"]:
                judge_accepted.append(copy.deepcopy(child))
                judge_scores.append(judge_result["confidence"])

            # -------------------------
            # Classifier with path
            # -------------------------
            text = make_classifier_text_input(path, parent_name, candidate_name)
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

            classifier_score = float(probs[1].item())
            classifier_accept = classifier_score >= classifier_threshold

            if classifier_accept:
                classifier_accepted.append(copy.deepcopy(child))
                classifier_scores.append(classifier_score)

            candidate_logs.append({
                "candidate": candidate_name,
                "raw": {
                    "accepted": raw_accept,
                },
                "semantic_v1_parent_only": {
                    "score": semantic_v1_score,
                    "accepted": semantic_v1_accept,
                },
                "semantic_v2_contextual": {
                    "score": semantic_v2_score,
                    "accepted": semantic_v2_accept,
                    "parent_score": semantic_v2_details["parent_score"],
                    "max_child_score": semantic_v2_details["max_child_score"],
                    "avg_child_score": semantic_v2_details["avg_child_score"],
                    "child_scores": semantic_v2_details["child_scores"],
                },
                "llm_judge": {
                    "accepted": judge_result["final_accept"],
                    "confidence": judge_result["confidence"],
                    "reason": judge_result.get("reason", ""),
                    "raw_response": judge_result.get("raw_response"),
                    "parsed": {
                        "accept": judge_result.get("accept"),
                        "is_type_of_parent": judge_result.get("is_type_of_parent"),
                        "is_redundant": judge_result.get("is_redundant"),
                        "final_accept": judge_result.get("final_accept"),
                    },
                },
                "classifier_with_path": {
                    "score": classifier_score,
                    "accepted": classifier_accept,
                },
            })

        if raw_accepted:
            raw_output = add_children_to_node_by_path(raw_output, path, raw_accepted)

        if semantic_v1_accepted:
            semantic_v1_output = add_children_to_node_by_path(semantic_v1_output, path, semantic_v1_accepted)

        if semantic_v2_accepted:
            semantic_v2_output = add_children_to_node_by_path(semantic_v2_output, path, semantic_v2_accepted)

        if judge_accepted:
            judge_output = add_children_to_node_by_path(judge_output, path, judge_accepted)

        if classifier_accepted:
            classifier_output = add_children_to_node_by_path(classifier_output, path, classifier_accepted)

        full_log.append({
            "prompt_variant": prompt_variant,
            "parent_path": path,
            "parent": parent_name,
            "seed_existing_children": seed_existing_children,
            "seed_siblings": seed_siblings,
            "generation_prompt": prompt,
            "raw_generation_response": raw_generation,
            "raw_extracted_candidates": raw_candidates,
            "prefilter_rejections": prefilter_rejections,
            "filtered_candidates": [child["name"] for child in filtered_candidates],
            "raw_accepted_children": [child["name"] for child in raw_accepted],
            "semantic_v1_accepted_children": [child["name"] for child in semantic_v1_accepted],
            "semantic_v2_accepted_children": [child["name"] for child in semantic_v2_accepted],
            "judge_accepted_children": [child["name"] for child in judge_accepted],
            "classifier_accepted_children": [child["name"] for child in classifier_accepted],
            "candidate_logs": candidate_logs,
            "summary": {
                "raw_num_valid": len(raw_accepted),
                "semantic_v1_num_valid": len(semantic_v1_accepted),
                "semantic_v2_num_valid": len(semantic_v2_accepted),
                "judge_num_valid": len(judge_accepted),
                "classifier_num_valid": len(classifier_accepted),
                "semantic_v1_avg_score": float(sum(semantic_v1_scores) / len(semantic_v1_scores)) if semantic_v1_scores else None,
                "semantic_v2_avg_score": float(sum(semantic_v2_scores) / len(semantic_v2_scores)) if semantic_v2_scores else None,
                "judge_avg_confidence": float(sum(judge_scores) / len(judge_scores)) if judge_scores else None,
                "classifier_avg_score": float(sum(classifier_scores) / len(classifier_scores)) if classifier_scores else None,
            }
        })

        print("=" * 80)
        print(f"Processed seed node: {' > '.join(path)}")
        print(f"Prompt variant: {prompt_variant}")
        print(f"Raw generated candidates: {raw_candidates}")
        print(f"Filtered candidates: {[child['name'] for child in filtered_candidates]}")
        print(f"Raw accepted: {[child['name'] for child in raw_accepted]}")
        print(f"Semantic V1 accepted: {[child['name'] for child in semantic_v1_accepted]}")
        print(f"Semantic V2 accepted: {[child['name'] for child in semantic_v2_accepted]}")
        print(f"Judge accepted: {[child['name'] for child in judge_accepted]}")
        print(f"Classifier accepted: {[child['name'] for child in classifier_accepted]}")
        print("=" * 80)

    raw_output = reorder_taxonomy_keys(raw_output)
    semantic_v1_output = reorder_taxonomy_keys(semantic_v1_output)
    semantic_v2_output = reorder_taxonomy_keys(semantic_v2_output)
    judge_output = reorder_taxonomy_keys(judge_output)
    classifier_output = reorder_taxonomy_keys(classifier_output)

    raw_path = os.path.join(variant_output_dir, "expanded_raw.json")
    semantic_v1_path = os.path.join(variant_output_dir, "expanded_semantic_parent_only.json")
    semantic_v2_path = os.path.join(variant_output_dir, "expanded_semantic_contextual.json")
    judge_path = os.path.join(variant_output_dir, "expanded_llm_judge.json")
    classifier_path = os.path.join(variant_output_dir, "expanded_classifier_path.json")
    log_path = os.path.join(variant_output_dir, "shared_generation_eval_log.json")

    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_output, f, indent=4, ensure_ascii=False)

    with open(semantic_v1_path, "w", encoding="utf-8") as f:
        json.dump(semantic_v1_output, f, indent=4, ensure_ascii=False)

    with open(semantic_v2_path, "w", encoding="utf-8") as f:
        json.dump(semantic_v2_output, f, indent=4, ensure_ascii=False)

    with open(judge_path, "w", encoding="utf-8") as f:
        json.dump(judge_output, f, indent=4, ensure_ascii=False)

    with open(classifier_path, "w", encoding="utf-8") as f:
        json.dump(classifier_output, f, indent=4, ensure_ascii=False)

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(full_log, f, indent=4, ensure_ascii=False)

    print("\nDone.")
    print(f"Prompt variant used: {prompt_variant}")
    print(f"Raw output saved to: {raw_path}")
    print(f"Semantic V1 output saved to: {semantic_v1_path}")
    print(f"Semantic V2 output saved to: {semantic_v2_path}")
    print(f"LLM-judge output saved to: {judge_path}")
    print(f"Classifier-with-path output saved to: {classifier_path}")
    print(f"Shared evaluation log saved to: {log_path}")

    return {
        "raw_output": raw_output,
        "semantic_v1_output": semantic_v1_output,
        "semantic_v2_output": semantic_v2_output,
        "judge_output": judge_output,
        "classifier_output": classifier_output,
        "full_log": full_log,
        "raw_path": raw_path,
        "semantic_v1_path": semantic_v1_path,
        "semantic_v2_path": semantic_v2_path,
        "judge_path": judge_path,
        "classifier_path": classifier_path,
        "log_path": log_path,
    }

if __name__ == "__main__":
    all_results = {}

    for variant in PROMPT_VARIANTS_TO_RUN:
        print("\n" + "=" * 100)
        print(f"Running ablation for prompt variant: {variant}")
        print("=" * 100)

        all_results[variant] = run_shared_generation_multi_validator_eval(
            prompt_variant=variant,
            num_children=NUM_CHILDREN,
        )

    print("\nAll prompt variants completed.")