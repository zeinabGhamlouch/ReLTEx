"""Prepare visible inputs, verify external runtimes, and export accepted placement policies."""
import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess

from evaluate import DATASETS, HERE, ROUNDS, digest, norm, read, require

METHOD_NAMES = {"taxoexpan": "TaxoExpan", "temp": "TEMP", "taxobell": "TaxoBell",
                "codetaxo": "CodeTaxo", "taxoria": "Taxoria"}
RECORD = {"taxoexpan": ("query_id", "ranking"), "temp": ("query_id", "ranking"),
          "taxobell": ("candidate_id", "bc")}


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, sort_keys=True, indent=2)
        file.write("\n")


def frozen_file(bundle, name):
    manifest = read(bundle / "manifest.json")
    path = bundle / name
    require(digest(path) == manifest["payload_sha256"][name], f"Frozen file differs: {name}")
    return path


def visible(bundle, dataset):
    return {key: read(frozen_file(bundle, f"visible/{dataset}-{key}.json"))
            for key in ("dag", "occurrences", "identities", "memberships")}


def prepare(bundle, method, dataset, output):
    keys = ["dag", "occurrences"]
    if method != "taxoria":
        keys.extend(("identities", "memberships"))
    sources = {key: frozen_file(bundle, f"visible/{dataset}-{key}.json") for key in keys}
    output.mkdir(parents=True)
    for key, path in sources.items():
        shutil.copyfile(path, output / f"{key}.json")
    write(output / "manifest.json", {"method": method, "dataset": dataset,
                                      "sha256": {f"{key}.json": digest(path) for key, path in sources.items()}})


def native_records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as file:
        for record in file:
            yield json.loads(record)


def ranking_predictions(method, inputs, paths):
    ids, membership = inputs["identities"], inputs["memberships"]
    candidates, parents = ids["candidate_labels_by_id"], ids["seed_labels_by_id"]
    parent_by_label = {label: key for key, label in parents.items()}
    ranked = {}
    id_field, field = RECORD[method]
    for path in paths:
        for row in native_records(path):
            query = row[id_field]
            if query not in candidates:
                require(method == "taxoexpan" and len(paths) == 2,
                        f"Unexpected query: {query}")
                continue
            label = next((row[key] for key in ("exact_label", "label") if key in row), None)
            require(label == candidates[query] and query not in ranked, f"Invalid ranking identity: {query}")
            entries = row[field]["ranking"] if method == "taxobell" else row[field]
            if method == "taxoexpan":
                parent_ids = [parent_by_label.get(entry["parent_label"]) for entry in entries]
            elif method == "temp":
                parent_ids = [entry[0] for entry in entries]
            else:
                parent_ids = entries
            require(len(parent_ids) == len(parents) and set(parent_ids) == parents.keys(),
                    f"Ranking parent coverage differs: {query}")
            ranked[query] = parent_ids[0]
    require(ranked.keys() == candidates.keys(), "Ranking candidate coverage differs")
    return {run: {(parents[ranked[q]], candidates[q]) for q in membership[run]} for run in ROUNDS}


def export_predictions(bundle, method, dataset, paths):
    inputs = ({"dag": read(frozen_file(bundle, f"visible/{dataset}-dag.json"))}
              if method == "taxoria" else visible(bundle, dataset))
    if method in RECORD:
        predictions = ranking_predictions(method, inputs, paths)
    elif method == "codetaxo":
        require(len(paths) == 1, "Supply the accepted resolver's six-round edge export")
        predictions = read(paths[0])
    else:
        require(len(paths) == len(ROUNDS), "Supply the six completed Taxoria round directories in order")
        predictions = {}
        for index, (run, path) in enumerate(zip(ROUNDS, paths, strict=True), 1):
            complete = read(path / "complete.json")
            contract = read(path / "contract.json")
            require(contract["round"] == index and not contract["pilot"]
                    and contract["dataset"] == ("schema" if dataset == "schema_org" else dataset),
                    f"Taxoria production contract differs: {run}")
            result = path / "evaluation_pairs.json"
            require(digest(result) == complete["output_sha256"]["evaluation_pairs.json"], f"Taxoria edge hash differs: {run}")
            predictions[run] = read(result)
    require(set(predictions) == set(ROUNDS), "Expected six prediction rounds")
    seed = {norm(label) for label in inputs["dag"]["nodes"]}
    labels = inputs.get("identities", {}).get("candidate_labels_by_id", {})
    output = {}
    for run, pairs in predictions.items():
        normalized = {(norm(parent), norm(child)) for parent, child in pairs}
        require(all(parent in seed and child and child not in seed for parent, child in normalized),
                f"Invalid normalized placement: {run}")
        if method != "taxoria":
            eligible = {norm(labels[q]) for q in inputs["memberships"][run]}
            children = {child for _, child in normalized}
            require(children <= eligible and (method == "codetaxo" or children == eligible),
                    f"Historical candidate membership differs: {run}")
        output[run] = sorted(normalized)
    return output


def assemble(bundle, method, dataset, predictions, output, allow_different=False):
    manifest = read(bundle / "manifest.json")
    path = f"predictions/{dataset}.json"
    expected = read(frozen_file(bundle, path))
    require(set(predictions) == set(ROUNDS), "Prediction fragment must contain all six rounds")
    for run, pairs in predictions.items():
        require(allow_different or pairs == expected[run][METHOD_NAMES[method]],
                f"Predictions differ from the accepted experiment: {run}. Use --allow-different for comparison.")
    if allow_different:
        seed = {norm(label) for label in visible(bundle, dataset)["dag"]["nodes"]}
        require(all(p in seed and c and c not in seed and p == norm(p) and c == norm(c)
                    for pairs in predictions.values() for p, c in pairs), "Invalid normalized comparison fragment")
    output.mkdir(parents=True)
    receipts = {}
    for name in manifest["payload_sha256"]:
        src = frozen_file(bundle, name)
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name == path:
            for run, pairs in predictions.items():
                expected[run][METHOD_NAMES[method]] = pairs
            write(dest, expected)
        else:
            shutil.copyfile(src, dest)
        receipts[name] = digest(dest)
    manifest["payload_sha256"] = receipts
    manifest["placement_overlay"] = {"method": method, "dataset": dataset, "allow_different": allow_different}
    write(output / "manifest.json", manifest)


def verify_upstream(method, checkout):
    settings = read(HERE / method / "protocol.json")["upstream"]
    head = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    require(bool(re.fullmatch("[0-9a-f]{40}", head)), "Invalid Git revision")
    if settings.get("comparison_revision"):
        require(head == settings["comparison_revision"], "Checkout is at a different comparison revision")
    expected = settings["reference_files"]
    require(expected, "No relevant upstream file fingerprints are established")
    for name, sha in expected.items():
        require(digest(checkout / name) == sha, f"Upstream source differs: {name}")
    print(f"{method} {head}: {len(expected)} relevant source files match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHOD_NAMES)
    parser.add_argument("operation", choices=("prepare", "export", "assemble", "verify-upstream"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--bundle", type=Path, default=HERE / "local")
    parser.add_argument("--native", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--allow-different", action="store_true", help="Compare new placements against the historical oracle")
    args = parser.parse_args()
    if args.operation == "verify-upstream":
        require(args.checkout is not None, "Supply --checkout")
        verify_upstream(args.method, args.checkout)
        return
    require(args.dataset is not None and args.output is not None and not args.output.exists(),
            "Specify a dataset and a fresh output path")
    if args.operation == "prepare":
        prepare(args.bundle, args.method, args.dataset, args.output)
        return
    require(args.native, "Supply --native")
    if args.operation == "export":
        write(args.output, export_predictions(args.bundle, args.method, args.dataset, args.native))
    else:
        require(len(args.native) == 1, "Supply one normalized prediction fragment")
        assemble(args.bundle, args.method, args.dataset, read(args.native[0]), args.output, args.allow_different)


if __name__ == "__main__":
    main()

