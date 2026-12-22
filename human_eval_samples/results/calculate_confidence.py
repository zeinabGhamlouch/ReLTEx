
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "majority_vote"

DETAIL_FILE = RESULTS_DIR / "majority_vote_detailed.csv"
SUMMARY_FILE = RESULTS_DIR / "majority_vote_summary.csv"
OUTPUT_FILE = RESULTS_DIR / "confidence_intervals.csv"

N_BOOTSTRAP = 10_000
SEED = 42

METRIC_NAMES = {
    "correct_direct_child": "HC",
    "correct_granularity": "GC",
    "non_redundant": "NR",
    "exact_gold_recovery": "ER",
    "semantic_gold_recovery": "SR",
}

MODEL_NAMES = {
    "model1": "Llama3.2",
    "model2": "DeepSeek-R1",
    "model3": "Mistral",
    "model4": "Qwen3",
}

DATASET_NAMES = {
    "env": "SemEval Env",
    "schema": "Schema.org",
}

# ============================================================
# 1. LOAD THE ORIGINAL MAJORITY-VOTE FILES
# ============================================================

detailed = pd.read_csv(DETAIL_FILE)
summary = pd.read_csv(SUMMARY_FILE)

print(f"Loaded {len(detailed)} criterion-level records.")

# ============================================================
# 2. KEEP ONLY APPLICABLE EVALUATION CRITERIA
# ============================================================

# Expansion-quality criteria apply to novel-enrichment entries.
expansion_criteria = {
    "correct_direct_child",
    "correct_granularity",
    "non_redundant",
    "novel_enrichment",
}

# Recovery criteria apply to recovery entries.
recovery_criteria = {
    "exact_gold_recovery",
    "semantic_gold_recovery",
}

applicable = (
    (
        detailed["evaluation_type"].eq("novel_enrichment")
        & detailed["criterion"].isin(expansion_criteria)
    )
    |
    (
        detailed["evaluation_type"].eq("recovery")
        & detailed["criterion"].isin(recovery_criteria)
    )
)

detailed = detailed.loc[applicable].copy()

print(
    f"Applicable criterion-level records: {len(detailed)}"
)

# ============================================================
# 3. CONVERT MAJORITY VOTES TO 0 AND 1
# ============================================================

vote_map = {
    "True": 1,
    "False": 0,
}

detailed["vote"] = (
    detailed["majority_vote"]
    .astype("string")
    .str.strip()
    .map(vote_map)
)

if detailed["vote"].isna().any():
    bad = detailed[detailed["vote"].isna()]

    raise ValueError(
        f"Found {len(bad)} missing or invalid majority votes."
    )

detailed["vote"] = detailed["vote"].astype(int)

# Identify parents using their full taxonomy paths.
# A parent name alone may occur in multiple branches.
detailed["parent_id"] = detailed["path_to_parent"]

if detailed["parent_id"].isna().any():
    raise ValueError(
        "Some records have missing parent paths."
    )

# ============================================================
# 4. VERIFY COUNTS AGAINST THE ORIGINAL SUMMARY
# ============================================================

check = (
    detailed.groupby(
        ["sample_set", "criterion"]
    )
    .agg(
        positive_majority=("vote", "sum"),
        total_items=("vote", "size"),
    )
    .reset_index()
)

# The original summary includes an OVERALL aggregation.
# Exclude it because we are checking individual sample sets.
summary_individual = summary.loc[
    summary["sample_set"] != "OVERALL",
    [
        "sample_set",
        "criterion",
        "positive_majority",
        "total_items",
    ],
].copy()

merged = check.merge(
    summary_individual,
    on=["sample_set", "criterion"],
    suffixes=("_calculated", "_original"),
    how="outer",
    indicator=True,
)

if not (merged["_merge"] == "both").all():
    print("\nGroups that do not match:")
    print(
        merged.loc[
            merged["_merge"] != "both"
        ].to_string(index=False)
    )

    raise ValueError(
        "Detailed and summary files contain different groups."
    )

for column in ["positive_majority", "total_items"]:
    calculated = merged[f"{column}_calculated"]
    original = merged[f"{column}_original"]

    if not (calculated == original).all():
        print(f"\nMismatch in {column}:")

        print(
            merged.loc[
                calculated != original
            ].to_string(index=False)
        )

        raise ValueError(
            f"Detailed results do not match summary: {column}"
        )

print("PASS: Detailed votes match the original summary.")

# ============================================================
# 5. CALCULATE 95% PARENT-CLUSTER BOOTSTRAP INTERVALS
# ============================================================

rng = np.random.default_rng(SEED)

results = []

for (sample_set, criterion), group in detailed.groupby(
    ["sample_set", "criterion"],
    sort=True,
):

    # Keep all concept votes from the same parent together.
    parent_groups = [
        parent_group["vote"].to_numpy(dtype=int)
        for _, parent_group in group.groupby(
            "parent_id",
            sort=True,
        )
    ]

    n_parents = len(parent_groups)

    positives = int(group["vote"].sum())
    denominator = len(group)

    observed_score = positives / denominator

    bootstrap_scores = np.empty(N_BOOTSTRAP)

    for b in range(N_BOOTSTRAP):

        # Sample parent clusters WITH replacement.
        sampled_indices = rng.integers(
            low=0,
            high=n_parents,
            size=n_parents,
        )

        total_positive = sum(
            parent_groups[i].sum()
            for i in sampled_indices
        )

        total_items = sum(
            len(parent_groups[i])
            for i in sampled_indices
        )

        bootstrap_scores[b] = (
            total_positive / total_items
        )

    ci_low, ci_high = np.quantile(
        bootstrap_scores,
        [0.025, 0.975],
    )

    # Example sample_set: model1env
    model_key = sample_set[:6]
    dataset_key = sample_set[6:]

    results.append(
        {
            "dataset": DATASET_NAMES.get(
                dataset_key,
                dataset_key,
            ),
            "model": MODEL_NAMES.get(
                model_key,
                model_key,
            ),
            "metric": METRIC_NAMES.get(
                criterion,
                criterion,
            ),
            "positive_votes": positives,
            "denominator": denominator,
            "n_parent_clusters": n_parents,
            "score": observed_score,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
        }
    )

# ============================================================
# 6. ORGANIZE AND SAVE THE RESULTS
# ============================================================

df = pd.DataFrame(results)

dataset_order = [
    "SemEval Env",
    "Schema.org",
]

model_order = [
    "Llama3.2",
    "DeepSeek-R1",
    "Mistral",
    "Qwen3",
]

metric_order = [
    "HC",
    "GC",
    "NR",
    "ER",
    "SR",
    "novel_enrichment",
]

df["dataset"] = pd.Categorical(
    df["dataset"],
    categories=dataset_order,
    ordered=True,
)

df["model"] = pd.Categorical(
    df["model"],
    categories=model_order,
    ordered=True,
)

df["metric"] = pd.Categorical(
    df["metric"],
    categories=metric_order,
    ordered=True,
)

df = df.sort_values(
    ["dataset", "model", "metric"]
)

df.to_csv(OUTPUT_FILE, index=False)

print(
    "\n95% PARENT-CLUSTER BOOTSTRAP "
    "CONFIDENCE INTERVALS\n"
)

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print(f"\nSaved: {OUTPUT_FILE}")