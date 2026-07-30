#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ANNOTATOR_FOLDERS = {
    "alessa": BASE_DIR / "env-schema_alessa",
    "mehwish": BASE_DIR / "env-schema_mehwish",
    "pablo": BASE_DIR / "env-schema_pablo",
}

OUTPUT_DIR = BASE_DIR / "majority_vote"

CRITERIA = (
    "correct_direct_child",
    "correct_granularity",
    "non_redundant",
    "exact_gold_recovery",
    "semantic_gold_recovery",
)

SUMMARY_METRICS = (
    "correct_direct_child",
    "correct_granularity",
    "non_redundant",
    "novel_enrichment",
    "exact_gold_recovery",
    "semantic_gold_recovery",
)

RECOVERY_ONLY_CRITERIA = {
    "exact_gold_recovery",
    "semantic_gold_recovery",
}


# ============================================================
# HELPERS
# ============================================================

def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().split())


def load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path}: {error}"
        ) from error


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def get_json_files(folder: Path) -> dict[str, Path]:
    """
    Return:
        sample_set -> JSON file path
    """

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder does not exist: {folder}"
        )

    files_by_sample_set: dict[str, Path] = {}

    for path in sorted(folder.glob("*.json")):
        data = load_json(path)

        sample_set = normalize_text(
            data.get("sample_set", "")
        )

        if not sample_set:
            raise ValueError(
                f"Missing sample_set in {path}"
            )

        if sample_set in files_by_sample_set:
            raise ValueError(
                f"Duplicate sample_set '{sample_set}' "
                f"in folder {folder}"
            )

        files_by_sample_set[sample_set] = path

    return files_by_sample_set


def load_sample_annotations(
    path: Path,
) -> tuple[dict, dict[tuple[str, ...], dict[str, bool]]]:
    """
    Load one sample-set JSON file.

    Records are indexed by:
        item_id
        path_to_parent
        parent
        generated_node
        evaluation_type
    """

    data = load_json(path)

    annotations = data.get("annotations", [])

    if not isinstance(annotations, list):
        raise ValueError(
            f"'annotations' must be a list in {path}"
        )

    records: dict[
        tuple[str, ...],
        dict[str, bool],
    ] = {}

    for item in annotations:
        item_id = normalize_text(
            item.get("item_id", "")
        )

        path_to_parent = normalize_text(
            item.get("path_to_parent", "")
        )

        parent = normalize_text(
            item.get("parent", "")
        )

        evaluation_type = normalize_text(
            item.get("evaluation_type", "")
        )

        node_votes = item.get("node_votes", {})

        if not isinstance(node_votes, dict):
            raise ValueError(
                f"Invalid node_votes in {path}, "
                f"item {item_id}"
            )

        for generated_node, votes in node_votes.items():
            normalized_node = normalize_text(
                generated_node
            )

            if not isinstance(votes, dict):
                raise ValueError(
                    f"Invalid votes for node "
                    f"'{generated_node}' in {path}"
                )

            labels: dict[str, bool] = {}

            for criterion in CRITERIA:
                if criterion not in votes:
                    raise ValueError(
                        f"Missing criterion '{criterion}' "
                        f"for node '{generated_node}' "
                        f"in {path}"
                    )

                value = votes[criterion]

                if not isinstance(value, bool):
                    raise ValueError(
                        f"{criterion} must be true or false "
                        f"for node '{generated_node}' "
                        f"in {path}. Found: {value!r}"
                    )

                labels[criterion] = value

            key = (
                item_id,
                path_to_parent,
                parent,
                normalized_node,
                evaluation_type,
            )

            if key in records:
                raise ValueError(
                    f"Duplicate generated-node key "
                    f"in {path}: {key}"
                )

            records[key] = labels

    return data, records


def compute_majority(values: list[bool]) -> bool:
    """
    For three annotators:
        at least two True -> True
        otherwise -> False
    """

    if len(values) % 2 == 0:
        raise ValueError(
            "Majority voting requires an odd number "
            "of annotators to avoid ties."
        )

    return sum(values) > len(values) / 2


def make_empty_counts() -> dict[str, dict[str, int]]:
    return {
        metric: {
            "positive": 0,
            "total": 0,
        }
        for metric in SUMMARY_METRICS
    }


def append_summary_row(
    rows: list[dict[str, Any]],
    sample_set: str,
    criterion: str,
    positive: int,
    total: int,
) -> None:
    rate = positive / total if total > 0 else None

    rows.append(
        {
            "sample_set": sample_set,
            "criterion": criterion,
            "positive_majority": positive,
            "total_items": total,
            "positive_rate": (
                round(rate, 6)
                if rate is not None
                else ""
            ),
            "positive_percentage": (
                round(rate * 100, 2)
                if rate is not None
                else ""
            ),
        }
    )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def main() -> int:
    try:
        files_by_annotator = {
            annotator: get_json_files(folder)
            for annotator, folder
            in ANNOTATOR_FOLDERS.items()
        }
    except Exception as error:
        print(f"ERROR: {error}")
        return 1

    annotators = list(ANNOTATOR_FOLDERS.keys())

    sample_sets_per_annotator = {
        annotator: set(files.keys())
        for annotator, files
        in files_by_annotator.items()
    }

    reference_annotator = annotators[0]

    reference_sample_sets = sample_sets_per_annotator[
        reference_annotator
    ]

    for annotator, sample_sets in (
        sample_sets_per_annotator.items()
    ):
        if sample_sets != reference_sample_sets:
            missing = reference_sample_sets - sample_sets
            extra = sample_sets - reference_sample_sets

            print(
                f"ERROR: sample sets are not aligned "
                f"for {annotator}."
            )

            if missing:
                print(f"Missing: {sorted(missing)}")

            if extra:
                print(f"Extra: {sorted(extra)}")

            return 1

    sample_sets = sorted(reference_sample_sets)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("MAJORITY-VOTE HUMAN EVALUATION")
    print("=" * 78)

    print(
        f"\nAnnotators: {', '.join(annotators)}"
    )

    print(
        f"Sample sets: {len(sample_sets)}"
    )

    summary_rows: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []

    overall_counts = make_empty_counts()

    for sample_set in sample_sets:
        print(f"\nProcessing: {sample_set}")

        data_by_annotator: dict[str, dict] = {}

        records_by_annotator: dict[
            str,
            dict[tuple[str, ...], dict[str, bool]],
        ] = {}

        try:
            for annotator in annotators:
                data, records = load_sample_annotations(
                    files_by_annotator[
                        annotator
                    ][sample_set]
                )

                data_by_annotator[annotator] = data
                records_by_annotator[
                    annotator
                ] = records

        except Exception as error:
            print(f"ERROR: {error}")
            return 1

        reference_keys = set(
            records_by_annotator[
                reference_annotator
            ].keys()
        )

        for annotator in annotators:
            annotator_keys = set(
                records_by_annotator[
                    annotator
                ].keys()
            )

            if annotator_keys != reference_keys:
                missing = reference_keys - annotator_keys
                extra = annotator_keys - reference_keys

                print(
                    f"ERROR: generated nodes are not "
                    f"aligned for {annotator} "
                    f"in sample set {sample_set}."
                )

                if missing:
                    print(
                        f"Missing generated nodes: "
                        f"{len(missing)}"
                    )

                if extra:
                    print(
                        f"Extra generated nodes: "
                        f"{len(extra)}"
                    )

                return 1

        output_data = json.loads(
            json.dumps(
                data_by_annotator[
                    reference_annotator
                ]
            )
        )

        output_data["annotator"] = "majority_vote"

        sample_counts = make_empty_counts()

        for item in output_data["annotations"]:
            item_id = normalize_text(
                item.get("item_id", "")
            )

            path_to_parent = normalize_text(
                item.get("path_to_parent", "")
            )

            parent = normalize_text(
                item.get("parent", "")
            )

            evaluation_type = normalize_text(
                item.get("evaluation_type", "")
            )

            for generated_node in list(
                item["node_votes"].keys()
            ):
                normalized_node = normalize_text(
                    generated_node
                )

                key = (
                    item_id,
                    path_to_parent,
                    parent,
                    normalized_node,
                    evaluation_type,
                )

                final_votes: dict[str, bool] = {}

                for criterion in CRITERIA:
                    annotator_values = [
                        records_by_annotator[
                            annotator
                        ][key][criterion]
                        for annotator in annotators
                    ]

                    majority_value = compute_majority(
                        annotator_values
                    )

                    final_votes[criterion] = majority_value

                    # Expansion-quality metrics
                    if criterion in (
                        "correct_direct_child",
                        "correct_granularity",
                        "non_redundant",
                    ):
                        should_include = (
                            evaluation_type == "novel_enrichment"
                        )

                    # Recovery metrics
                    else:
                        should_include = (
                            evaluation_type == "recovery"
                        )

                    if should_include:
                        sample_counts[
                            criterion
                        ]["total"] += 1

                        overall_counts[
                            criterion
                        ]["total"] += 1

                        if majority_value:
                            sample_counts[
                                criterion
                            ]["positive"] += 1

                            overall_counts[
                                criterion
                            ]["positive"] += 1

                    detailed_rows.append(
                        {
                            "sample_set": sample_set,
                            "item_id": item_id,
                            "path_to_parent":
                                path_to_parent,
                            "parent": parent,
                            "generated_node":
                                normalized_node,
                            "evaluation_type":
                                evaluation_type,
                            "criterion": criterion,
                            "alessa_vote":
                                records_by_annotator[
                                    "alessa"
                                ][key][criterion],
                            "mehwish_vote":
                                records_by_annotator[
                                    "mehwish"
                                ][key][criterion],
                            "pablo_vote":
                                records_by_annotator[
                                    "pablo"
                                ][key][criterion],
                            "majority_vote":
                                majority_value,
                        }
                    )

                novel_enrichment = (
                    final_votes["correct_direct_child"]
                    and final_votes["correct_granularity"]
                    and final_votes["non_redundant"]
                )

                final_votes["novel_enrichment"] = (
                    novel_enrichment
                )

                if evaluation_type == "novel_enrichment":
                    sample_counts[
                        "novel_enrichment"
                    ]["total"] += 1

                    overall_counts[
                        "novel_enrichment"
                    ]["total"] += 1

                    if novel_enrichment:
                        sample_counts[
                            "novel_enrichment"
                        ]["positive"] += 1

                        overall_counts[
                            "novel_enrichment"
                        ]["positive"] += 1

                    detailed_rows.append(
                        {
                            "sample_set": sample_set,
                            "item_id": item_id,
                            "path_to_parent":
                                path_to_parent,
                            "parent": parent,
                            "generated_node":
                                normalized_node,
                            "evaluation_type":
                                evaluation_type,
                            "criterion":
                                "novel_enrichment",
                            "alessa_vote": "",
                            "mehwish_vote": "",
                            "pablo_vote": "",
                            "majority_vote":
                                novel_enrichment,
                        }
                    )

                item["node_votes"][
                    generated_node
                ] = final_votes

        output_path = (
            OUTPUT_DIR / f"{sample_set}.json"
        )

        save_json(
            output_path,
            output_data,
        )

        print(
            f"  Saved majority-vote JSON: "
            f"{output_path.name}"
        )

        for metric in SUMMARY_METRICS:
            append_summary_row(
                rows=summary_rows,
                sample_set=sample_set,
                criterion=metric,
                positive=sample_counts[
                    metric
                ]["positive"],
                total=sample_counts[
                    metric
                ]["total"],
            )

    for metric in SUMMARY_METRICS:
        append_summary_row(
            rows=summary_rows,
            sample_set="OVERALL",
            criterion=metric,
            positive=overall_counts[
                metric
            ]["positive"],
            total=overall_counts[
                metric
            ]["total"],
        )

    summary_path = (
        OUTPUT_DIR
        / "majority_vote_summary.csv"
    )

    detailed_path = (
        OUTPUT_DIR
        / "majority_vote_detailed.csv"
    )

    write_csv(
        summary_path,
        summary_rows,
    )

    write_csv(
        detailed_path,
        detailed_rows,
    )

    print("\n" + "=" * 78)
    print("FINAL OUTPUTS")
    print("=" * 78)

    print(
        f"\nMajority-vote JSON files:\n"
        f"{OUTPUT_DIR}"
    )

    print(
        f"\nSummary results:\n"
        f"{summary_path}"
    )

    print(
        f"\nDetailed votes:\n"
        f"{detailed_path}"
    )

    print("\nOverall majority-vote results:")

    print("-" * 76)

    print(
        f"{'Criterion':30s}"
        f"{'Positive':>12s}"
        f"{'Total':>12s}"
        f"{'Rate':>12s}"
    )

    print("-" * 76)

    for metric in SUMMARY_METRICS:
        positive = overall_counts[
            metric
        ]["positive"]

        total = overall_counts[
            metric
        ]["total"]

        rate = (
            positive / total
            if total > 0
            else float("nan")
        )

        print(
            f"{metric:30s}"
            f"{positive:12d}"
            f"{total:12d}"
            f"{rate:12.3f}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())