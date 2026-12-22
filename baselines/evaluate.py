"""Verify and reproduce the harmonized ReLTEx baseline comparison."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
DATASETS = {"environment": "SemEval-2016 Environment", "schema_org": "Schema.org"}
DENOMINATORS = {"environment": 52, "schema_org": 184}
METHODS = ("LLM only", "TaxoExpan", "TEMP", "TaxoBell", "Taxoria", "CodeTaxo", "ReLTEx")
ROUNDS = tuple(f"round{i}" for i in range(1, 7))
PRIMARY = ("exact_local_relation_recall", "soft_recall", "wu_palmer_overall")
METRICS = (*PRIMARY, "global_exact_concept_coverage", "wu_palmer_found", "distinct_emitted_relations")
THRESHOLD = 0.85
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, records, fields=None):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def norm(label):
    return label.strip().lower()


def normalize_pairs(pairs, seed):
    normalized = {(norm(parent), norm(child)) for parent, child in pairs}
    require(all(parent in seed and child for parent, child in normalized), "Invalid prediction placement")
    return {(parent, child) for parent, child in normalized if child not in seed}


class DAG:
    def __init__(self, nodes, edges):
        parents = {norm(node): set() for node in nodes}
        require(len(parents) == len(nodes), "Visible seed has normalized collisions")
        for parent, child in edges:
            parent, child = norm(parent), norm(child)
            require(parent in parents and child in parents, "Edge leaves the visible seed")
            parents[child].add(parent)
        require(sum(not incoming for incoming in parents.values()) == 1, "Expected one visible root")
        self.depth, self.ancestors = {}, {}
        active = set()

        def resolve(node):
            require(node not in active, "Visible seed has a cycle")
            if node in self.depth:
                return
            active.add(node)
            for parent in parents[node]:
                resolve(parent)
            self.depth[node] = 1 + max((self.depth[p] for p in parents[node]), default=0)
            self.ancestors[node] = {node}.union(*(self.ancestors[p] for p in parents[node]))
            active.remove(node)

        for node in parents:
            resolve(node)

    def similarity(self, first, second):
        common = self.ancestors[first] & self.ancestors[second]
        return 2 * max(self.depth[node] for node in common) / (self.depth[first] + self.depth[second])


def score(dag, gold, pairs, denominator, semantic):
    require(len(gold) == denominator and denominator > 0, "Gold denominator differs")
    by_parent, by_child = defaultdict(list), defaultdict(list)
    for parent, child in sorted(normalize_pairs(pairs, dag.depth)):
        by_parent[parent].append(child)
        by_child[child].append(parent)
    detail = []
    for index, row in enumerate(gold, 1):
        parent, child = norm(row["gold_parent"]), norm(row["term"])
        require(parent in dag.depth and child not in dag.depth, "Gold crosses the visible boundary")
        actual, local = by_child.get(child, []), by_parent.get(parent, [])
        label, cosine = semantic(child, local, index) if local else (None, None)
        require((label is None and cosine is None) or (label in local and cosine is not None),
                "SoftRecall winner is outside the actual local placements")
        detail.append({
            "gold_row": index, "local_exact_hit": parent in actual, "globally_found": bool(actual),
            "wup_best": max((dag.similarity(anchor, parent) for anchor in actual), default=0.0),
            "soft_best_label_normalized": label, "soft_best_cosine": cosine,
            "soft_recall_hit": cosine is not None and cosine >= THRESHOLD,
        })
    found = sum(row["globally_found"] for row in detail)
    exact = sum(row["local_exact_hit"] for row in detail)
    soft = sum(row["soft_recall_hit"] for row in detail)
    wup = math.fsum(row["wup_best"] for row in detail)
    return {
        "gold_relations": denominator, "gold_concepts_found": found, "exact_local_hits": exact,
        "soft_hits": soft, "exact_local_relation_recall": exact / denominator,
        "soft_recall": soft / denominator, "wu_palmer_overall": wup / denominator,
        "global_exact_concept_coverage": found / denominator, "wu_palmer_found": wup / found if found else None,
        "distinct_emitted_relations": sum(map(len, by_parent.values())),
    }, detail


def aggregate(records):
    groups = defaultdict(dict)
    for row in records:
        key = (row["dataset"], row["method"])
        require(row["pool"] not in groups[key], f"Duplicate round: {key}")
        groups[key][row["pool"]] = row
    require(set(groups) == {(d, m) for d in DATASETS.values() for m in METHODS}, "Comparison coverage differs")
    totals = []
    for dataset in DATASETS.values():
        for method in METHODS:
            group = groups[dataset, method]
            require(set(group) == set(ROUNDS), f"Invalid six-round membership: {dataset}/{method}")
            result = {"dataset": dataset, "method": method}
            for metric in METRICS:
                values = [float(group[run][metric]) for run in ROUNDS if group[run][metric] not in ("", None)]
                scale = 1 if metric == "distinct_emitted_relations" else 100
                result[metric + "_mean"] = scale * statistics.mean(values) if values else None
                result[metric + "_sample_sd"] = scale * statistics.stdev(values) if len(values) > 1 else None
                result[metric + "_defined_rounds"] = len(values)
            totals.append(result)
    return totals


def verified_bundle(bundle, workspace):
    manifest = read(bundle / "manifest.json")
    require(manifest["revision"] == REVISION, "Unexpected BGE revision")
    for name, expected in manifest["payload_sha256"].items():
        require(digest(bundle / name) == expected, f"Frozen payload changed: {name}")
    if workspace:
        for name, expected in manifest["sources"].items():
            require(digest(workspace / name) == expected, f"Historical source changed: {name}")
    return manifest


def encoder(snapshot, manifest):
    require(snapshot.is_dir(), "Pinned local BGE snapshot unavailable")
    require({p.relative_to(snapshot).as_posix(): digest(p) for p in snapshot.rglob("*") if p.is_file()}
            == manifest["snapshot_sha256"], "Pinned BGE snapshot file hashes differ")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        import numpy as np
        import sentence_transformers as st
        import torch
        import transformers
    except ImportError as error:
        raise SystemExit(f"SoftRecall dependency unavailable: {error}") from error
    torch.set_num_threads(1)
    model = st.SentenceTransformer(str(snapshot), device="cpu", local_files_only=True)

    def encode(labels):
        ordered = sorted(labels)
        values = model.encode(ordered, batch_size=32, convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=False)
        require(np.isfinite(values).all() and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5),
                "Nonfinite or non-normalized embeddings")
        vectors = dict(zip(ordered, values, strict=True))

        def match(child, labels, index=None, historical=False):
            cosines = np.stack([vectors[label] for label in labels]) @ vectors[child]
            position = int(np.argmax(cosines))
            cosine = cosines[position] if historical else np.clip(cosines[position], -1, 1)
            return labels[position], float(cosine)

        return match

    versions = {"numpy": np.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
                "sentence_transformers": st.__version__}
    return encode, versions


def input_labels(state, select):
    _, gold, predictions = state
    parent_labels = {norm(row["gold_parent"]) for row in gold}
    labels = {norm(row["term"]) for row in gold}
    labels.update(c for methods in predictions.values() for method, pairs in methods.items() if select(method)
                  for p, c in pairs if p in parent_labels)
    return labels


def encoded_matchers(bundle, manifest, states, snapshot):
    encode, versions = encoder(snapshot, manifest)
    replay = read(bundle / "evaluation_only/historical-soft-replay.json")
    replay_labels = {s for row in replay for s in [row["term"], *row["predicted_children"]]}
    profiles = {
        "environment": input_labels(states["environment"], lambda m: m not in ("Taxoria", "CodeTaxo")),
        "schema_org": input_labels(states["schema_org"], lambda m: m != "CodeTaxo"),
        "code": set.union(*(input_labels(state, lambda m: m == "CodeTaxo") for state in states.values())),
    }
    taxoria_labels = input_labels(states["environment"], lambda m: m == "Taxoria")
    profiles["environment_taxoria"] = taxoria_labels
    errors, maximum = [], {}
    matchers = {}
    for key, labels in profiles.items():
        print(f"Encoding {key} with {len(labels | replay_labels)} labels on CPU", flush=True)
        match = encode(labels | replay_labels)
        matchers[key] = match
        deltas = []
        for index, row in enumerate(replay, 1):
            if not row["predicted_children"]:
                require(not row["soft_hit"], "Empty historical SoftRecall set recorded as hit")
                continue
            winner, cosine = match(row["term"], row["predicted_children"], historical=True)
            delta = abs(cosine - row["best_semantic_match_score"])
            deltas.append(delta)
            if delta:
                errors.append({"level": "historical spelling replay", "key": f"{key}/{index}",
                               "field": "cosine", "actual": cosine, "reference": row["best_semantic_match_score"],
                               "absolute_delta": delta})
            require(winner == row["best_semantic_match_prediction"] and (cosine >= THRESHOLD) == row["soft_hit"]
                    and delta <= 1e-5, f"Historical SoftRecall replay differs: {key}/{index}")
        maximum[key] = max(deltas)
    return matchers, versions, maximum, errors


def relation_index(bundle):
    archived = rows(bundle / "evaluation_only/archived-relations.csv")
    indexed = {(r["dataset"], r["pool"], r["method"], int(r["gold_row"])): r for r in archived}
    expected = {(dataset, run, method, index)
                for key, dataset in DATASETS.items() for run in ROUNDS for method in METHODS if method != "CodeTaxo"
                for index in range(1, DENOMINATORS[key] + 1)}
    require(len(indexed) == len(archived) and set(indexed) == expected, "Archived per-relation coverage differs")
    return indexed


def difference(errors, level, key, field, actual, expected, tolerance=0.0):
    if isinstance(actual, bool):
        expected = expected == "True" if isinstance(expected, str) else expected
    elif isinstance(actual, (float, int)) and expected not in (None, ""):
        expected = float(expected)
    elif expected == "":
        expected = None
    if actual == expected:
        return
    delta = abs(actual - expected) if isinstance(actual, (float, int)) and not isinstance(actual, bool) and isinstance(expected, float) else None
    errors.append({"level": level, "key": "/".join(map(str, key)), "field": field, "actual": actual,
                   "reference": expected, "absolute_delta": delta})
    return delta is None or delta > tolerance


def replay_placements(bundle, manifest, snapshot, archived):
    states = {}
    for key in DATASETS:
        graph = read(bundle / f"visible/{key}-dag.json")
        states[key] = (DAG(graph["nodes"], graph["edges"]), read(bundle / f"evaluation_only/{key}-gold.json"),
                       read(bundle / f"predictions/{key}.json"))
    reference = relation_index(bundle)
    changes = read(bundle / "evaluation_only/codetaxo-relation-changes.json")
    matchers, versions, maximum, errors = encoded_matchers(bundle, manifest, states, snapshot)
    result, relations, failures = [], [], 0
    compared = 0
    counts = {(r["dataset"], r["method"], r["pool"]): r for r in archived}
    for key, (dag, gold, predictions) in states.items():
        dataset = DATASETS[key]
        for method in METHODS:
            profile = "code" if method == "CodeTaxo" else (
                "environment_taxoria" if (key, method) == ("environment", "Taxoria") else key)
            for run in ROUNDS:
                summary, detail = score(dag, gold, predictions[run][method], DENOMINATORS[key], matchers[profile])
                row = {"dataset": dataset, "method": method, "pool": run, **summary}
                result.append(row)
                for field in summary:
                    saved = counts[dataset, method, run].get(field)
                    if saved not in ("", None) or field == "wu_palmer_found":
                        failures += bool(difference(errors, "round", (dataset, method, run), field,
                                                    summary[field], saved, 1e-12))
                for item in detail:
                    relations.append({"dataset": dataset, "method": method, "pool": run, **item})
                    ident = dataset, run, method, item["gold_row"]
                    if ident not in reference:
                        continue
                    compared += 1
                    for field in item.keys() - {"gold_row"}:
                        failures += bool(difference(errors, "relation", ident, field, item[field],
                                                    reference[ident][field], 1e-5 if field == "soft_best_cosine" else 1e-12))
                if method == "CodeTaxo":
                    for baseline, flags in changes[key][run].items():
                        for flag, expected in flags.items():
                            before = {i for i in range(1, len(gold) + 1)
                                      if reference[dataset, run, baseline, i][flag] == "True"}
                            after = {d["gold_row"] for d in detail if d[flag]}
                            for direction, ids in (("gained", after - before), ("lost", before - after)):
                                failures += bool(difference(errors, "CodeTaxo transitions", (dataset, run, baseline),
                                                            f"{flag}/{direction}", sorted(ids), expected[direction]))
    return result, relations, errors, failures, {
        "embedding_runtime": versions, "historical_replay_max_abs_delta": maximum,
        "archived_relation_rows_compared": compared,
        "codetaxo_relation_rows_checked_via_transitions": 6 * sum(DENOMINATORS.values()),
    }


def latex(path, totals):
    lookup = {(r["dataset"], r["method"]): r for r in totals}
    body = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
            r" & \multicolumn{3}{c}{SemEval-2016 Environment} & \multicolumn{3}{c}{Schema.org} \\",
            r"Method & Recall & SoftRecall & WuP & Recall & SoftRecall & WuP \\", r"\midrule"]
    for method in METHODS:
        cells = [f"${lookup[d, method][m+'_mean']:.2f} \\pm {lookup[d, method][m+'_sample_sd']:.2f}$"
                 for d in DATASETS.values() for m in PRIMARY]
        body.append(" & ".join([method, *cells]) + r" \\")
    body.extend([r"\bottomrule", r"\end{tabular}"])
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(body) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("saved", "placements"))
    parser.add_argument("--bundle", type=Path, help="Local frozen input directory")
    parser.add_argument("--workspace", type=Path, help="Also verify original source bytes under this root")
    parser.add_argument("--snapshot", type=Path, help="Existing pinned local BGE snapshot directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for outputs")
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh output directory")
    require(args.mode != "placements" or args.snapshot is not None, "Placement replay requires --snapshot")
    bundle = args.bundle or HERE / "local"
    if args.mode == "saved" and args.bundle is None and args.workspace is None:
        reference = HERE / "reference"
        manifest = read(reference / "manifest.json")
        for name, expected in manifest["sha256"].items():
            require(digest(reference / name) == expected, f"Reference hash differs: {name}")
    else:
        manifest = verified_bundle(bundle, args.workspace)
        reference = bundle / "reference"
    archived = rows(reference / "per_round.csv")
    archived_totals = rows(reference / "combined_dataset_comparison.csv")
    round_rows, relation_rows, errors, failures, metadata = archived, None, [], 0, {}
    if args.mode == "placements":
        round_rows, relation_rows, errors, failures, metadata = replay_placements(
            bundle, manifest, args.snapshot, archived)
    denominators = {label: DENOMINATORS[key] for key, label in DATASETS.items()}
    for row in round_rows:
        if row.get("gold_relations") not in (None, ""):
            require(int(row["gold_relations"]) == denominators[row["dataset"]], "Saved gold denominator differs")
    totals = aggregate(round_rows)
    for row, expected in zip(totals, archived_totals, strict=True):
        key = row["dataset"], row["method"]
        require(key == (expected["dataset"], expected["method"]), "Aggregate order differs")
        for field in row.keys() & expected.keys() - {"dataset", "method"}:
            failures += bool(difference(errors, "aggregate", key, field, row[field], expected[field], 1e-10))
    args.output.mkdir(parents=True)
    csv_write(args.output / "per-round.csv", round_rows)
    csv_write(args.output / "aggregate.csv", totals)
    if relation_rows is not None:
        csv_write(args.output / "per-relation.csv", relation_rows)
    csv_write(args.output / "differences.csv", errors,
              ["level", "key", "field", "actual", "reference", "absolute_delta"])
    latex(args.output / "comparison.tex", totals)
    report = {"mode": args.mode, "rounds": len(round_rows), "aggregate_rows": len(totals),
              "exact_differences": len(errors), "outside_tolerance": failures, **metadata}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
