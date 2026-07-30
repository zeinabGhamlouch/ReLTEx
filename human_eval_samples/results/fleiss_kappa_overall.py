from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


# CONFIG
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


# HELPERS
def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().split())


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_json_files(folder: Path) -> dict[str, Path]:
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
                f"in {folder}"
            )

        files_by_sample_set[sample_set] = path

    return files_by_sample_set


def load_annotations(
    path: Path,
) -> dict[tuple[str, ...], dict[str, bool]]:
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


def should_include(
    criterion: str,
    evaluation_type: str,
) -> bool:

    if criterion in RECOVERY_ONLY_CRITERIA:
        return evaluation_type == "recovery"

    return True


def fleiss_kappa_binary(
    ratings: list[list[bool]],
) -> float:

    if not ratings:
        return math.nan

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

    per_item_agreement = []

    for positive_count in positive_counts:
        negative_count = (
            n_annotators - positive_count
        )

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

    positive_rate = (
        sum(positive_counts)
        / (n_items * n_annotators)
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
        return math.nan

    return (
        observed_agreement
        - expected_agreement
    ) / denominator

# MAIN
def main() -> int:
    try:
        files_by_annotator = {
            annotator: get_json_files(folder)
            for annotator, folder
            in ANNOTATOR_FOLDERS.items()
        }

        sample_sets_per_annotator = {
            annotator: set(files.keys())
            for annotator, files
            in files_by_annotator.items()
        }

        common_sample_sets = set.intersection(
            *sample_sets_per_annotator.values()
        )

        if not common_sample_sets:
            raise ValueError(
                "There are no sample sets shared "
                "by all annotators."
            )

        annotators = list(
            ANNOTATOR_FOLDERS.keys()
        )

        annotations_by_annotator: dict[
            str,
            dict[tuple[str, ...], dict[str, bool]],
        ] = {
            annotator: {}
            for annotator in annotators
        }

        for annotator in annotators:
            for sample_set in sorted(
                common_sample_sets
            ):
                records = load_annotations(
                    files_by_annotator[
                        annotator
                    ][sample_set]
                )

                annotations_by_annotator[
                    annotator
                ].update(records)

        reference_annotator = annotators[0]

        reference_keys = set(
            annotations_by_annotator[
                reference_annotator
            ].keys()
        )

        for annotator in annotators:
            annotator_keys = set(
                annotations_by_annotator[
                    annotator
                ].keys()
            )

            if annotator_keys != reference_keys:
                raise ValueError(
                    f"Generated nodes are not "
                    f"aligned for {annotator}."
                )

        pooled_ratings: list[
            list[bool]
        ] = []

        for criterion in CRITERIA:
            for key in sorted(reference_keys):
                evaluation_type = key[5]

                if not should_include(
                    criterion,
                    evaluation_type,
                ):
                    continue

                ratings = [
                    annotations_by_annotator[
                        annotator
                    ][key][criterion]
                    for annotator in annotators
                ]

                pooled_ratings.append(ratings)

        overall_kappa = fleiss_kappa_binary(
            pooled_ratings
        )

        if math.isnan(overall_kappa):
            print("NA")
        else:
            print(f"{overall_kappa:.4f}")

        return 0

    except Exception as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())