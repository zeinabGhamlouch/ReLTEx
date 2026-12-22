# TaxoBell

Mishra et al., TaxoBell: Gaussian Box Embeddings for Self-Supervised Taxonomy Expansion (2026). [Upstream source](https://github.com/sahilmishra0012/TaxoBell).

Use the local label-only adaptation and dense Bhattacharyya coefficient top-1. Retain the joint Gaussian-box objective, batch and shuffle behavior, canonical tie order, and numerical rank gates. Refit for 3 Environment or 44 Schema.org epochs. KL and wider budgets are sensitivity outputs.

Obtain the pinned BERT snapshot, accepted prepared inputs, the development and refit receipts, the verified checkpoint and production-shaped parity fixture. Environment uses the three v1 updates. Schema.org uses the Task 4 development gate and Task 5 workflow with its inherited deployment modules. One RTX 3090 was used. Budget about three hours for Schema.org development on that GPU.

## Runtime and execution

[protocol.json](protocol.json) contains the per-dataset parameters, exact entry-point digests, native CLI bindings, and offline runtime settings. The compared upstream pin is `8a7ec9d2090f53fa51ad3440107ea617d006a6e0`. The sampled file hashes match. The historical repository-wide revision remains unestablished. Provision the approved deployment subset in an isolated scratch directory. The public adapter stages visible data but still requires the accepted native input serializer, authorized deployment files, and assets.

From the ReLTEx repository root, use `environment` or `schema_org`. Prepare may be run independently to produce a gold-free input projection. The stage list prints the parameters required for each native command.

```console
python -B baselines/execute.py taxobell prepare --dataset environment --bundle BUNDLE --output VISIBLE_ENV
python -B baselines/execute.py taxobell prepare --dataset schema_org --bundle BUNDLE --output VISIBLE_SCHEMA
python -B baselines/stage.py taxobell environment
python -B baselines/stage.py taxobell schema_org
```

[Exact stage templates](../EXECUTION.md) list each dataset command. Render a plan before adding `--run`. To score an archived native output, export its six primary placement sets, assemble a verified evaluation bundle, and run the [harmonized evaluator](../README.md).

```console
python -B baselines/execute.py taxobell export --dataset environment --bundle BUNDLE --native NATIVE_EXPORT --output PLACEMENTS.json
python -B baselines/execute.py taxobell assemble --dataset environment --bundle BUNDLE --native PLACEMENTS.json --output REPLAY_BUNDLE
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE --output METRICS
```

Replace the dataset with `schema_org` for Schema.org. Supply the native rankings JSONL or JSONL.gz stream. The export selects the BC ranking.

## Limits

Upstream redistribution rights remain unresolved. Refits and inference are conditional on checkpoint access and native verification receipts. Some historical configurations bind job-era artifacts inside the scratch layout. This package does not rewrite those bindings or bypass parity gates. [Redistribution and access](../ASSET_ACCESS.md).

## Model-facing input preparation

Prepare the model-facing Environment JSON or the three Schema.org graph and candidate files with `native_prepare.py taxobell --dataset DATASET --bundle BUNDLE --output NATIVE`. Add `--prepared APPROVED_SCHEMA_INPUTS` to stage both sampled triplet lists and the original manifest by hash. The accepted sampler reproduced both lists in the CPU fixture.

[Dependency closure and access](../DEPENDENCY_CLOSURE.md).
