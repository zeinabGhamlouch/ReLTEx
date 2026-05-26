"""
Prepare SemEval-style taxonomy expansion data for Taxoria+.

Input format (.taxo):
    relation_id<TAB>child<TAB>parent

Outputs per taxonomy:
    - <name>_gold_edges.tsv
    - <name>_seed_edges.tsv
    - <name>_hidden_test.jsonl
    - <name>_meta.json
    - <name>_gold_tree.json
    - <name>_seed_tree.json

Main behavior:
    - Build a graph taxonomy from the gold file
    - Hide leaf nodes only
    - Target exactly int(total_nodes * test_ratio) hidden test nodes
    - Use sibling-aware selection so parents keep at least `min_visible_siblings`
    - Optionally cap hidden children per parent with `max_hidden_per_parent`
    - Convert graph -> tree JSON for Taxoria
    - Duplicate multi-parent nodes when converting DAGs to trees
"""

from __future__ import annotations
import argparse
import codecs
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional


def read_taxo(path: Path) -> List[Tuple[str, str]]:
    edges = []
    with codecs.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(f"Bad line in {path}: {line}")
            _rid, child, parent = parts[:3]
            edges.append((parent, child))
    return edges


def remove_redundant_edges(edges: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    children = defaultdict(set)
    for p, c in edges:
        children[p].add(c)

    def has_path(src: str, dst: str, banned_edge=None) -> bool:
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
        if has_path(p, c, banned_edge=(p, c)):
            continue
        keep.append((p, c))
    return keep


def graph_maps(edges: List[Tuple[str, str]]):
    children = defaultdict(list)
    parents = defaultdict(list)
    nodes = set()
    for p, c in edges:
        children[p].append(c)
        parents[c].append(p)
        nodes.add(p)
        nodes.add(c)
    for k in children:
        children[k] = sorted(children[k])
    for k in parents:
        parents[k] = sorted(parents[k])
    return children, parents, nodes


def find_roots(nodes: Set[str], parents: Dict[str, List[str]]) -> List[str]:
    return sorted([n for n in nodes if len(parents.get(n, [])) == 0])


def sibling_candidate_parents(
    nodes: Set[str],
    children: Dict[str, List[str]],
    parents: Dict[str, List[str]],
    min_visible_siblings: int,
) -> List[str]:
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
    edges: List[Tuple[str, str]],
    test_ratio: float,
    min_visible_siblings: int,
    seed: int,
    max_hidden_per_parent: Optional[int] = None,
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

    # Rebuild hidden_by_parent after final truncation so metadata is accurate
    hidden_set = set(hidden)
    final_hidden_by_parent = {}
    for p, terms in hidden_by_parent.items():
        kept_terms = [t for t in terms if t in hidden_set]
        if kept_terms:
            final_hidden_by_parent[p] = kept_terms

    return hidden, eval_target, final_hidden_by_parent


def make_seed_edges(edges: List[Tuple[str, str]], hidden_terms: Set[str]) -> List[Tuple[str, str]]:
    return [(p, c) for p, c in edges if c not in hidden_terms]


def term_parent_pairs(hidden_terms: List[str], parents: Dict[str, List[str]]) -> List[dict]:
    out = []
    for term in hidden_terms:
        gps = parents.get(term, [])
        if not gps:
            continue
        out.append({"term": term, "gold_parent": gps[0]})
    return out


def build_tree(children: Dict[str, List[str]], roots: List[str]):
    def build(node: str):
        return {
            "name": node,
            "children": [build(ch) for ch in children.get(node, [])]
        }

    if len(roots) == 1:
        return build(roots[0])

    return {
        "name": "__ROOT__",
        "children": [build(r) for r in roots]
    }


def write_edges(path: Path, edges: List[Tuple[str, str]]):
    with path.open("w", encoding="utf-8") as f:
        for p, c in edges:
            f.write(f"{c}\t{p}\n")


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: List[dict]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_one(
    input_path: Path,
    output_dir: Path,
    test_ratio: float,
    min_visible_siblings: int,
    seed: int,
    max_hidden_per_parent: Optional[int],
):
    name = input_path.stem
    raw_edges = read_taxo(input_path)
    gold_edges = sorted(remove_redundant_edges(raw_edges))
    gold_children, gold_parents, gold_nodes = graph_maps(gold_edges)
    roots = find_roots(gold_nodes, gold_parents)

    hidden_terms, eval_target, hidden_by_parent = choose_hidden_terms(
        gold_edges,
        test_ratio=test_ratio,
        min_visible_siblings=min_visible_siblings,
        seed=seed,
        max_hidden_per_parent=max_hidden_per_parent,
    )
    hidden_set = set(hidden_terms)

    seed_edges = sorted(make_seed_edges(gold_edges, hidden_set))
    seed_children, seed_parents, seed_nodes = graph_maps(seed_edges)
    seed_roots = find_roots(seed_nodes, seed_parents)

    hidden_rows = term_parent_pairs(hidden_terms, gold_parents)

    multi_parent_nodes = sorted([n for n in gold_nodes if len(gold_parents.get(n, [])) > 1])
    hidden_multi_parent = sorted([n for n in hidden_terms if len(gold_parents.get(n, [])) > 1])

    hidden_parent_distribution = {
        parent: len(terms)
        for parent, terms in sorted(hidden_by_parent.items())
    }

    meta = {
        "dataset": name,
        "input_file": str(input_path),
        "seed": seed,
        "test_ratio": test_ratio,
        "min_visible_siblings": min_visible_siblings,
        "max_hidden_per_parent": max_hidden_per_parent,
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
            max(hidden_parent_distribution.values()) if hidden_parent_distribution else 0
        ),
    }

    ds_dir = output_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)

    write_edges(ds_dir / f"{name}_gold_edges.tsv", gold_edges)
    write_edges(ds_dir / f"{name}_seed_edges.tsv", seed_edges)
    write_jsonl(ds_dir / f"{name}_hidden_test.jsonl", hidden_rows)
    write_json(ds_dir / f"{name}_gold_tree.json", build_tree(gold_children, roots))
    write_json(ds_dir / f"{name}_seed_tree.json", build_tree(seed_children, seed_roots))
    write_json(ds_dir / f"{name}_meta.json", meta)

    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("taxo_files", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("prepared_taxoria"))
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--min-visible-siblings", type=int, default=1)
    parser.add_argument(
        "--max-hidden-per-parent",
        type=int,
        default=None,
        help="Maximum number of hidden children allowed under any single parent. "
             "If omitted, no per-parent cap is applied.",
    )
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    if args.max_hidden_per_parent is not None and args.max_hidden_per_parent < 1:
        raise ValueError("--max-hidden-per-parent must be >= 1 when provided.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for p in args.taxo_files:
        summaries.append(
            prepare_one(
                input_path=p,
                output_dir=args.output_dir,
                test_ratio=args.test_ratio,
                min_visible_siblings=args.min_visible_siblings,
                seed=args.seed,
                max_hidden_per_parent=args.max_hidden_per_parent,
            )
        )

    write_json(args.output_dir / "summary.json", summaries)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
