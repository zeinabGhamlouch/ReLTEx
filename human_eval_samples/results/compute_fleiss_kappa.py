from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent

ANNOTATOR_FOLDERS = {
    "alessa": BASE_DIR / "env-schema_alessa",
    "mehwish": BASE_DIR / "env-schema_mehwish",
    "pablo": BASE_DIR / "env-schema_pablo",
}


CRITERIA = (
    "correct_direct_child",
    "correct_granularity",
    "non_redundant",
    "exact_gold_recovery",
    "semantic_gold_recovery",
)


RECOVERY_ONLY_CRITERIA = {
    "exact_gold_recovery",
    "semantic_gold_recovery",
}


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


def get_json_files(folder: Path) -> dict[str, Path]:
    files_by_sample_set: dict[str, Path] = {}

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder does not exist: {folder}"
        )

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
                f"in {folder}"
            )

        files_by_sample_set[sample_set] = path

    return files_by_sample_set


def load_annotations(
    path: Path,
) -> dict[tuple[str, ...], dict[str, bool]]:
    """
    Return annotations indexed by a complete generated-node key.

    Key:
        sample_set
        item_id
        path_to_parent
        parent
        generated_node
        evaluation_type
    """
    data = load_json(path)

    sample_set = normalize_text(
        data.get("sample_set", "")
    )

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
            generated_node = normalize_text(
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
                        f"Missing criterion "
                        f"'{criterion}' for node "
                        f"'{generated_node}' in {path}"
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
                sample_set,
                item_id,
                path_to_parent,
                parent,
                generated_node,
                evaluation_type,
            )

            if key in records:
                raise ValueError(
                    f"Duplicate node key in {path}: {key}"
                )

            records[key] = labels

    return records


def fleiss_kappa_binary(
    ratings: list[list[bool]],
) -> dict[str, float | int]:
    """
    Compute Fleiss' Kappa for binary labels.

    Each row represents one generated node.
    Each column represents one annotator.
    """
    if not ratings:
        return {
            "n_items": 0,
            "n_annotators": 0,
            "positive_rate": math.nan,
            "observed_agreement": math.nan,
            "expected_agreement": math.nan,
            "unanimous_rate": math.nan,
            "kappa": math.nan,
        }

    n_items = len(ratings)
    n_annotators = len(ratings[0])

    if n_annotators < 2:
        raise ValueError(
            "At least two annotators are required."
        )

    if any(
        len(row) != n_annotators
        for row in ratings
    ):
        raise ValueError(
            "All items must have the same "
            "number of annotators."
        )

    positive_counts = [
        sum(row)
        for row in ratings
    ]

    negative_counts = [
        n_annotators - positive_count
        for positive_count in positive_counts
    ]

    per_item_agreement = []

    for positive_count, negative_count in zip(
        positive_counts,
        negative_counts,
    ):
        agreement = (
            positive_count * (positive_count - 1)
            + negative_count * (negative_count - 1)
        ) / (
            n_annotators
            * (n_annotators - 1)
        )

        per_item_agreement.append(agreement)

    observed_agreement = (
        sum(per_item_agreement) / n_items
    )

    total_ratings = (
        n_items * n_annotators
    )

    positive_rate = (
        sum(positive_counts) / total_ratings
    )

    negative_rate = 1.0 - positive_rate

    expected_agreement = (
        positive_rate**2
        + negative_rate**2
    )

    denominator = (
        1.0 - expected_agreement
    )

    if math.isclose(
        denominator,
        0.0,
        abs_tol=1e-15,
    ):
        kappa = math.nan
    else:
        kappa = (
            observed_agreement
            - expected_agreement
        ) / denominator

    unanimous_rate = (
        sum(
            1
            for positive_count
            in positive_counts
            if positive_count
            in (0, n_annotators)
        )
        / n_items
    )

    return {
        "n_items": n_items,
        "n_annotators": n_annotators,
        "positive_rate": positive_rate,
        "observed_agreement": observed_agreement,
        "expected_agreement": expected_agreement,
        "unanimous_rate": unanimous_rate,
        "kappa": kappa,
    }


def format_number(value: float | int) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "NA"

        return f"{value:.4f}"

    return str(value)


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

    sample_sets_per_annotator = {
        annotator: set(files.keys())
        for annotator, files
        in files_by_annotator.items()
    }

    common_sample_sets = set.intersection(
        *sample_sets_per_annotator.values()
    )

    if not common_sample_sets:
        print(
            "ERROR: There are no sample sets shared "
            "by all annotators."
        )
        return 1

    sample_sets = sorted(common_sample_sets)

    print(
        "Temporary analysis using only sample sets "
        "completed by all annotators:"
    )

    for sample_set in sample_sets:
        print(f"  - {sample_set}")

    excluded_sets = sorted(
        set.union(
            *sample_sets_per_annotator.values()
        ) - common_sample_sets
    )

    if excluded_sets:
        print(
            "\nExcluded incomplete sample sets:"
        )

        for sample_set in excluded_sets:
            print(f"  - {sample_set}")


    annotators = list(ANNOTATOR_FOLDERS.keys())

    annotations_by_annotator: dict[
        str,
        dict[tuple[str, ...], dict[str, bool]],
    ] = {
        annotator: {}
        for annotator in annotators
    }

    try:
        for annotator in annotators:
            for sample_set in sample_sets:
                records = load_annotations(
                    files_by_annotator[
                        annotator
                    ][sample_set]
                )

                annotations_by_annotator[
                    annotator
                ].update(records)

    except Exception as error:
        print(f"ERROR: {error}")
        return 1

    reference_keys = set(
        annotations_by_annotator[
            "mehwish"
        ].keys()
    )

    for annotator in annotators:
        annotator_keys = set(
            annotations_by_annotator[
                annotator
            ].keys()
        )

        if annotator_keys != reference_keys:
            print(
                f"ERROR: generated nodes are not "
                f"aligned for {annotator}."
            )
            print(
                "Run check_alignment.py first."
            )
            return 1

    print(
        f"Annotators: {', '.join(annotators)}"
    )

    print(
        f"Sample sets: {len(sample_sets)}"
    )

    print(
        f"Generated-node items: "
        f"{len(reference_keys)}"
    )

    print(
        "\nOVERALL FLEISS' KAPPA"
    )

    print("-" * 105)

    print(
        f"{'Criterion':30s}"
        f"{'Items':>9s}"
        f"{'Positive':>12s}"
        f"{'Observed':>12s}"
        f"{'Expected':>12s}"
        f"{'Unanimous':>12s}"
        f"{'Kappa':>12s}"
    )

    overall_results: list[
        dict[str, Any]
    ] = []

    for criterion in CRITERIA:
        ratings: list[list[bool]] = []

        for key in sorted(reference_keys):
            evaluation_type = key[5]

            if (
                criterion
                in RECOVERY_ONLY_CRITERIA
                and evaluation_type != "recovery"
            ):
                continue

            row = [
                annotations_by_annotator[
                    annotator
                ][key][criterion]
                for annotator in annotators
            ]

            ratings.append(row)

        result = fleiss_kappa_binary(
            ratings
        )

        overall_results.append(
            {
                "criterion": criterion,
                **result,
            }
        )

        print(
            f"{criterion:30s}"
            f"{result['n_items']:9d}"
            f"{format_number(result['positive_rate']):>12s}"
            f"{format_number(result['observed_agreement']):>12s}"
            f"{format_number(result['expected_agreement']):>12s}"
            f"{format_number(result['unanimous_rate']):>12s}"
            f"{format_number(result['kappa']):>12s}"
        )

    by_sample_set_results: list[
        dict[str, Any]
    ] = []

    for sample_set in sample_sets:
        sample_keys = [
            key
            for key in reference_keys
            if key[0] == sample_set
        ]

        for criterion in CRITERIA:
            ratings: list[list[bool]] = []

            for key in sorted(sample_keys):
                evaluation_type = key[5]

                if (
                    criterion
                    in RECOVERY_ONLY_CRITERIA
                    and evaluation_type != "recovery"
                ):
                    continue

                ratings.append(
                    [
                        annotations_by_annotator[
                            annotator
                        ][key][criterion]
                        for annotator in annotators
                    ]
                )

            result = fleiss_kappa_binary(
                ratings
            )

            by_sample_set_results.append(
                {
                    "sample_set": sample_set,
                    "criterion": criterion,
                    **result,
                }
            )

    overall_path = (
        BASE_DIR
        / "fleiss_kappa_overall.csv"
    )

    by_set_path = (
        BASE_DIR
        / "fleiss_kappa_by_sample_set.csv"
    )

    write_csv(
        overall_path,
        overall_results,
    )

    write_csv(
        by_set_path,
        by_sample_set_results,
    )

    print(
        f"\nSaved overall results to:\n"
        f"{overall_path}"
    )

    print(
        f"\nSaved per-sample-set results to:\n"
        f"{by_set_path}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())