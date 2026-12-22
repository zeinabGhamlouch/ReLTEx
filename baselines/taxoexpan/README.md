# TaxoExpan

Shen et al., *TaxoExpan: Self-supervised Taxonomy Expansion with Position-Enhanced Graph Neural Network* (WWW 2020). [Upstream](https://github.com/mickeysjm/TaxoExpan)

Refit on the visible taxonomy for 27 epochs on Environment or 7 on Schema.org. Use 300-dimensional fastText features and attach each candidate to the top parent by raw BIM logit.

Use [the configuration](protocol.json) for model revisions and run settings and [Asset access](../ASSET_ACCESS.md) for dependencies. The [stage commands](../EXECUTION.md#taxoexpan) cover both datasets.

```console
python -B baselines/native_prepare.py taxoexpan --dataset DATASET --bundle VISIBLE_BUNDLE --output NATIVE
python -B baselines/execute.py taxoexpan export --dataset DATASET --bundle VISIBLE_BUNDLE --native RANKINGS --output PLACEMENTS.json
```

Set `DATASET` to `environment` or `schema_org`. For Environment, pass the original ranking stream followed by the incremental stream. For Schema.org, pass the complete ranking stream. To evaluate the frozen results, follow the [placement replay instructions](../README.md#replay-evaluation).
