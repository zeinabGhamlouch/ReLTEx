"""Rebuild or stage digest-verified native visible inputs without a gold-data dependency."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from evaluate import DATASETS, HERE, ROUNDS, digest, read, require
from execute import METHOD_NAMES, visible

CONTRACT = HERE / "native_contract.json"


def encoded(value, *, sort_keys=False, compact=False, crlf=False, ascii_only=False):
    data = json.dumps(value, ensure_ascii=ascii_only, sort_keys=sort_keys, indent=None if compact else 2) + "\n"
    return (data.replace("\n", "\r\n") if crlf else data).encode("utf-8")


def edge_order(tree, labels):
    """Keep the first occurrence of each directed relation in traversal order."""
    seen = {}

    def visit(node):
        parent = labels[node["name"]]
        for child in node["children"]:
            seen.setdefault((parent, labels[child["name"]]), None)
            visit(child)

    visit(tree)
    return list(seen)


def native_records(bundle, dataset, method, contract):
    inputs = visible(bundle, dataset)
    terms = inputs["identities"]["seed_labels_by_id"]
    candidates = inputs["identities"]["candidate_labels_by_id"]
    membership = inputs["memberships"]
    label_index = {name: key for key, name in terms.items()}
    environment = dataset == "environment"
    edges = edge_order(inputs["occurrences"], label_index)
    require(set(edges) == {(label_index[p], label_index[c]) for p, c in inputs["dag"]["edges"]},
            "Occurrence tree and visible DAG differ")
    require(set(membership) == set(ROUNDS), "Expected six candidate memberships")
    if method == "codetaxo":
        graph = {"terms": terms, "edges": edges if environment else sorted(edges),
                 "root": label_index[inputs["occurrences"]["name"]], "candidates": candidates, "rounds": membership}
        name = f"{dataset}.json"
        data = encoded(graph, sort_keys=True, compact=True)
        return {name: data, "manifest.json": encoded({name: {"sha256": hashlib.sha256(data).hexdigest()}},
                                                    sort_keys=True, compact=True)}
    validation = contract["development_ids"]
    training = set(terms) - set(validation)
    parents = defaultdict(set)
    outgoing = set()
    for parent, child in edges:
        parents[child].add(parent)
        outgoing.add(parent)
    require(len(validation) == len(set(validation)) and all(
        q in terms and q not in outgoing and len(parents[q]) == 1 and parents[q] <= training for q in validation),
        "Development partition is inconsistent with the visible DAG")
    dev = {query: next(iter(parents[query])) for query in sorted(validation)}
    if method == "taxoexpan":
        def tsv(records):
            return "".join("\t".join(row) + "\n" for row in records).encode("utf-8")

        files = {}
        for role in ("development", "full_seed"):
            prefix = f"{role}/{dataset}"
            files[f"{prefix}.terms"] = tsv(terms.items())
            files[f"{prefix}.taxo"] = tsv(edges if environment else sorted(edges))
            ids = training if role == "development" else terms
            files[f"{prefix}.terms.train"] = tsv((key,) for key in sorted(ids))
            files[f"{prefix}.terms.validation"] = tsv((key,) for key in sorted(dev) if role == "development")
            files[f"{prefix}.terms.test"] = b""
        return files
    if method == "taxobell" or not environment:
        edges = sorted(edges)
    train_edges = [(p, c) for p, c in edges if p in training and c in training]
    if method == "taxobell" and not environment:
        graph = {"development": {"edges": train_edges, "labels": {k: terms[k] for k in sorted(training)}},
                 "full_seed": {"edges": edges, "labels": terms},
                 "validation": {k: {"label": terms[k], "parent_id": p} for k, p in dev.items()}}
        return {"graphs.json": encoded(graph, sort_keys=True, crlf=True),
                "candidates.json": encoded(candidates, sort_keys=True, crlf=True, ascii_only=True),
                "evaluation_memberships.json": encoded(membership, sort_keys=True, crlf=True)}
    if method == "taxobell":
        candidates = dict(sorted(candidates.items(), key=lambda item: item[1]))
    graph = {"seed_terms": terms, "seed_edges": edges, "development_training_ids": sorted(training),
             "development_training_edges": train_edges, "development_queries": dev, "candidates": candidates}
    if environment:
        graph["runs"] = {name: sorted(ids) for name, ids in membership.items()}
    result = {"visible_inputs.json": encoded(graph, crlf=method == "taxobell" or not environment)}
    if method == "temp" and not environment:
        for name, nodes, relations in (("development", training, train_edges), ("full_seed", terms, edges)):
            result[f"{name}_routes.json"] = encoded(root_routes(nodes, relations), crlf=True)
    return result


def root_routes(nodes, edges):
    incoming = {node: [] for node in nodes}
    for parent, child in edges:
        incoming[child].append(parent)

    def visit(node):
        if not incoming[node]:
            yield [node]
        for parent in sorted(incoming[node]):
            for route in visit(parent):
                yield [node, *route]

    return [[node, route] for node in sorted(nodes) for route in visit(node)]


def stage_taxoria(source, pins):
    require(source is not None, "Taxoria requires an authorized native prepared directory")
    result = {}
    for name in pins:
        path = source / name
        require(path.is_file() and digest(path) == pins[name], f"Taxoria prepared file differs: {name}")
        result[name] = path.read_bytes()
    return result


def build(bundle, dataset, method, output, source=None):
    contract = read(CONTRACT)[dataset]
    pins = contract["pins"][method]
    files = stage_taxoria(source, pins) if method == "taxoria" else native_records(bundle, dataset, method, contract)
    for name, expected in pins.items():
        actual = hashlib.sha256(files[name]).hexdigest()
        require(actual == expected, f"Native input differs: {method}/{dataset}/{name} ({actual})")
    sidecars = contract.get("controlled_sidecars", {}).get(method, {}) if source is not None else {}
    for name, sha in sidecars.items():
        path = source / name
        require(digest(path) == sha, f"Native prepared sidecar differs: {name}")
        files[name] = path.read_bytes()
    output.mkdir(parents=True)
    for name, data in files.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return len(pins) + len(sidecars)


def compact_replay(bundle, output):
    """Select the minimum inputs for the existing verified evaluator."""
    manifest = read(bundle / "manifest.json")
    names = {f"{folder}/{name}" for folder, name in (
        ("reference", "per_round.csv"), ("reference", "combined_dataset_comparison.csv"),
        ("evaluation_only", "archived-relations.csv"), ("evaluation_only", "codetaxo-relation-changes.json"),
        ("evaluation_only", "historical-soft-replay.json"),
    )}
    for dataset in DATASETS:
        names.update((f"visible/{dataset}-dag.json", f"predictions/{dataset}.json",
                      f"evaluation_only/{dataset}-gold.json"))
    for name in names:
        require(digest(bundle / name) == manifest["payload_sha256"][name], f"Replay input differs: {name}")
    output.mkdir(parents=True)
    for name in sorted(names):
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundle / name, target)
    manifest["payload_sha256"] = {name: manifest["payload_sha256"][name] for name in sorted(names)}
    manifest.pop("sources", None)
    for info in manifest["datasets"].values():
        info.pop("seed_source", None)
    (output / "manifest.json").write_bytes(encoded(manifest, sort_keys=True))
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHOD_NAMES, "replay-bundle"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, help="Authorized Taxoria native prepared input directory")
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh output directory")
    if args.method == "replay-bundle":
        count = compact_replay(args.bundle, args.output)
    elif args.method == "codetaxo" and args.dataset is None:
        files, manifest = {}, {}
        for dataset, contract in read(CONTRACT).items():
            name = f"{dataset}.json"
            data = native_records(args.bundle, dataset, "codetaxo", contract)[name]
            sha = hashlib.sha256(data).hexdigest()
            require(sha == contract["pins"]["codetaxo"][name], f"CodeTaxo input differs: {dataset}")
            files[name] = data
            manifest[name] = {"sha256": sha}
        args.output.mkdir(parents=True)
        for name, data in files.items():
            (args.output / name).write_bytes(data)
        (args.output / "manifest.json").write_bytes(encoded(manifest, sort_keys=True, compact=True))
        count = len(files)
    else:
        require(args.dataset is not None, "Specify --dataset")
        count = build(args.bundle, args.dataset, args.method, args.output, args.prepared)
    print(f"Verified {count} payloads")


if __name__ == "__main__":
    main()
