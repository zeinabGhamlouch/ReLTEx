#!/usr/bin/env python3

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional


INPUT_PATH = Path("schema.org/raw_data/schema_org.json")
OUTPUT_DIR = Path("schema.org/split_data")
TEST_RATIO = 0.2
MIN_VISIBLE_SIBLINGS = 1
MAX_HIDDEN_PER_PARENT = 5
SEED = 13


def read_json_taxonomy(path: Path) -> List[Tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    edges = []

    def visit(node):
        parent = node.get("name")
        for child_node in node.get("children", []):
            child = child_node.get("name")
            if parent and child:
                edges.append((parent, child))
            visit(child_node)

    visit(data)
    return edges


def remove_redundant_edges(edges):
    children = defaultdict(set)
    for p, c in edges:
        children[p].add(c)

    def has_path(src, dst, banned_edge=None):
        stack = [src]
        seen = set()
        while stack:
            x = stack.pop()
            if x == dst:
                return True
            if x in seen:
                continue
            seen.add(x)
            for y in children.get(x, ()):
                if banned_edge and (x, y) == banned_edge:
                    continue
                stack.append(y)
        return False

    keep = []
    for p, c in edges:
        if not has_path(p, c, banned_edge=(p, c)):
            keep.append((p, c))
    return keep


def graph_maps(edges):
    children = defaultdict(set)
    parents = defaultdict(set)
    nodes = set()

    for p, c in edges:
        children[p].add(c)
        parents[c].add(p)
        nodes.add(p)
        nodes.add(c)

    children = {k: sorted(v) for k, v in children.items()}
    parents = {k: sorted(v) for k, v in parents.items()}

    return children, parents, nodes


def find_roots(nodes, parents):
    return sorted([n for n in nodes if len(parents.get(n, [])) == 0])


def sibling_candidate_parents(nodes, children, parents, min_visible_siblings):
    res = []

    for node in sorted(nodes):
        succ = children.get(node, [])

        if len(succ) <= min_visible_siblings:
            continue

        non_leaf_or_multi = [
            s for s in succ
            if len(children.get(s, [])) != 0 or len(parents.get(s, [])) != 1
        ]

        if len(non_leaf_or_multi) <= min_visible_siblings:
            res.append(node)

    return res


def choose_hidden_terms(
    edges,
    test_ratio,
    min_visible_siblings,
    seed,
    max_hidden_per_parent=None,
):
    children, parents, nodes = graph_maps(edges)
    eval_target = int(len(nodes) * test_ratio)
    rng = random.Random(seed)

    candidate_parents = sibling_candidate_parents(
        nodes, children, parents, min_visible_siblings
    )
    rng.shuffle(candidate_parents)

    hidden = []
    hidden_by_parent = {}

    for p in candidate_parents:
        succ = list(children.get(p, []))

        leaf_succ = [
            s for s in succ
            if len(children.get(s, [])) == 0 and len(parents.get(s, [])) == 1
        ]

        rng.shuffle(leaf_succ)

        take_n = min(
            len(succ) - min_visible_siblings,
            len(leaf_succ),
        )

        if max_hidden_per_parent is not None:
            take_n = min(take_n, max_hidden_per_parent)

        selected = leaf_succ[:take_n]
        hidden.extend(selected)
        hidden_by_parent[p] = selected

        if len(hidden) >= eval_target:
            break

    hidden = list(dict.fromkeys(hidden))

    if len(hidden) > eval_target:
        hidden = rng.sample(hidden, eval_target)

    hidden_set = set(hidden)
    final_hidden_by_parent = {}

    for p, terms in hidden_by_parent.items():
        kept_terms = [t for t in terms if t in hidden_set]
        if kept_terms:
            final_hidden_by_parent[p] = kept_terms

    return hidden, eval_target, final_hidden_by_parent


def make_seed_edges(edges, hidden_terms):
    return [(p, c) for p, c in edges if c not in hidden_terms]


def term_parent_pairs(hidden_terms, parents):
    out = []

    for term in hidden_terms:
        gps = parents.get(term, [])
        if gps:
            out.append({
                "term": term,
                "gold_parent": gps[0]
            })

    return out


def build_tree(children, roots):
    def build(node):
        return {
            "name": node,
            "source": "schema-org",
            "children": [build(ch) for ch in children.get(node, [])]
        }

    if len(roots) == 1:
        return build(roots[0])

    return {
        "name": "__ROOT__",
        "source": "schema-org",
        "children": [build(r) for r in roots]
    }


def write_edges(path, edges):
    with path.open("w", encoding="utf-8") as f:
        for p, c in edges:
            f.write(f"{c}\t{p}\n")


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    name = INPUT_PATH.stem

    raw_edges = sorted(set(read_json_taxonomy(INPUT_PATH)))
    gold_edges = sorted(remove_redundant_edges(raw_edges))

    gold_children, gold_parents, gold_nodes = graph_maps(gold_edges)
    roots = find_roots(gold_nodes, gold_parents)

    hidden_terms, eval_target, hidden_by_parent = choose_hidden_terms(
        gold_edges,
        test_ratio=TEST_RATIO,
        min_visible_siblings=MIN_VISIBLE_SIBLINGS,
        seed=SEED,
        max_hidden_per_parent=MAX_HIDDEN_PER_PARENT,
    )

    hidden_set = set(hidden_terms)

    seed_edges = sorted(make_seed_edges(gold_edges, hidden_set))
    seed_children, seed_parents, seed_nodes = graph_maps(seed_edges)
    seed_roots = find_roots(seed_nodes, seed_parents)

    hidden_rows = term_parent_pairs(hidden_terms, gold_parents)

    multi_parent_nodes = sorted([
        n for n in gold_nodes
        if len(gold_parents.get(n, [])) > 1
    ])

    hidden_multi_parent = sorted([
        n for n in hidden_terms
        if len(gold_parents.get(n, [])) > 1
    ])

    hidden_parent_distribution = {
        parent: len(terms)
        for parent, terms in sorted(hidden_by_parent.items())
    }

    meta = {
        "dataset": name,
        "input_file": str(INPUT_PATH),
        "seed": SEED,
        "test_ratio": TEST_RATIO,
        "min_visible_siblings": MIN_VISIBLE_SIBLINGS,
        "max_hidden_per_parent": MAX_HIDDEN_PER_PARENT,
        "num_gold_nodes": len(gold_nodes),
        "num_gold_edges": len(gold_edges),
        "num_seed_nodes": len(seed_nodes),
        "num_seed_edges": len(seed_edges),
        "num_hidden_terms": len(hidden_rows),
        "target_hidden_terms": eval_target,
        "roots_gold": roots,
        "roots_seed": seed_roots,
        "num_multi_parent_nodes_gold": len(multi_parent_nodes),
        "multi_parent_nodes_gold": multi_parent_nodes,
        "num_hidden_multi_parent_terms": len(hidden_multi_parent),
        "hidden_multi_parent_terms": hidden_multi_parent,
        "num_parents_with_hidden_terms": len(hidden_by_parent),
        "hidden_parent_distribution": hidden_parent_distribution,
        "max_hidden_terms_under_one_parent": (
            max(hidden_parent_distribution.values())
            if hidden_parent_distribution else 0
        ),
    }

    write_edges(OUTPUT_DIR / f"{name}_gold_edges.tsv", gold_edges)
    write_edges(OUTPUT_DIR / f"{name}_seed_edges.tsv", seed_edges)
    write_jsonl(OUTPUT_DIR / f"{name}_hidden_test.jsonl", hidden_rows)
    write_json(OUTPUT_DIR / f"{name}_gold_tree.json", build_tree(gold_children, roots))
    write_json(OUTPUT_DIR / f"{name}_seed_tree.json", build_tree(seed_children, seed_roots))
    write_json(OUTPUT_DIR / f"{name}_meta.json", meta)

    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
