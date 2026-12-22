# TaxoBell

Mishra et al., *TaxoBell: Gaussian Box Embeddings for Self-Supervised Taxonomy Expansion* (2026). [Upstream](https://github.com/sahilmishra0012/TaxoBell)

Use the label-only adaptation and attach to the top parent by dense Bhattacharyya coefficient, breaking ties by canonical parent ID. Select using visible BC MRR and refit for 3 Environment or 44 Schema.org epochs.

Use [the configuration](protocol.json) for model revisions and run settings and [Asset access](../ASSET_ACCESS.md) for dependencies. The [stage commands](../EXECUTION.md#taxobell) cover both datasets.

```console
python -B baselines/native_prepare.py taxobell --dataset DATASET --bundle VISIBLE_BUNDLE --output NATIVE
python -B baselines/execute.py taxobell export --dataset DATASET --bundle VISIBLE_BUNDLE --native RANKINGS --output PLACEMENTS.json
```

Set `DATASET` to `environment` or `schema_org`. Supply the native rankings JSONL or JSONL.gz stream. For Schema.org, use `--prepared APPROVED_PREPARED` to stage the original manifest and triplets. To evaluate the frozen results, follow the [placement replay instructions](../README.md#replay-evaluation).
