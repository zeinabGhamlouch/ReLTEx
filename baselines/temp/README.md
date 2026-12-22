# TEMP

Liu et al., *TEMP: Taxonomy Expansion with Dynamic Margin Loss through Taxonomy-Paths* (EMNLP 2021). [Upstream](https://github.com/liu-zichen/TEMP)

Use BERT without definitions. Rank each parent by the maximum logit across its query-to-root routes, breaking ties by parent ID. Select the earliest visible Hit@1 maximum, then refit for 58 Environment or 71 Schema.org epochs.

Use [the configuration](protocol.json) for model revisions and run settings and [Asset access](../ASSET_ACCESS.md) for dependencies. The [stage commands](../EXECUTION.md#temp) cover both datasets.

```console
python -B baselines/native_prepare.py temp --dataset DATASET --bundle VISIBLE_BUNDLE --output NATIVE
python -B baselines/execute.py temp export --dataset DATASET --bundle VISIBLE_BUNDLE --native RANKINGS --output PLACEMENTS.json
```

Set `DATASET` to `environment` or `schema_org`. Supply the native rankings JSONL or JSONL.gz stream. For Schema.org, use `--prepared APPROVED_PREPARED` to stage the original manifest. To evaluate the frozen results, follow the [placement replay instructions](../README.md#replay-evaluation).
