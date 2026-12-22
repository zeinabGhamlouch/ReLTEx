# Taxoria

Ghamlouch and Alam, *Enriching Taxonomies Using Large Language Models*. [Upstream](https://github.com/zeinabGhamlouch/Taxoria)

Generate independently with Mistral and Ollama. Visit each original non-root occurrence once, request five children, validate with BGE cosine ? 0.90, and preserve the seed during insertion.

Use [the configuration](protocol.json) for model revisions and run settings and [Asset access](../ASSET_ACCESS.md) for dependencies. The [stage commands](../EXECUTION.md#taxoria) cover both datasets.

```console
python -B baselines/native_prepare.py taxoria --dataset DATASET --bundle VISIBLE_BUNDLE --prepared APPROVED_NATIVE_INPUTS --output NATIVE
python -B baselines/execute.py taxoria export --dataset DATASET --bundle VISIBLE_BUNDLE --native ROUND1 ROUND2 ROUND3 ROUND4 ROUND5 ROUND6 --output PLACEMENTS.json
```

Set `DATASET` to `environment` or `schema_org`. Stage the accepted prepared files and run each round with its configured seed. Supply the six completed native round directories in order. To evaluate the frozen results, follow the [placement replay instructions](../README.md#replay-evaluation).
