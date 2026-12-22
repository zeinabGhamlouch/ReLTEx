# TaxoExpan

Shen et al., TaxoExpan: Self-supervised Taxonomy Expansion with Position-Enhanced Graph Neural Network (WWW 2020). [Upstream source](https://github.com/mickeysjm/TaxoExpan).

Harmonize the visible DAG and FastText vectors, select on visible leaves, refit on the full visible seed, and retain the original graph scorer and candidate-order tie behavior. Environment consumes the original and incremental ranking streams together. Schema.org uses epoch 7 and runs the fixture, production scorer, original scorer, and verification.

Obtain the matched Apache-2.0 graph/model source, the accepted experiment-local graph and vector adapters, the Python 3.7 CPU stack, and the pinned 300-dimensional FastText binary or authorized frozen vectors. The workspace holds both selected checkpoints. The Schema.org ranking took roughly 62 seconds on the recorded CPU. FastText extraction used a 24 GiB allocation.

## Runtime and execution

[protocol.json](protocol.json) contains the per-dataset parameters, exact entry-point digests, native CLI bindings, and offline runtime settings. The compared upstream pin is `3e383365019836f6eb4e19063237a6fa4e6c8c74`. The sampled file hashes match. The historical repository-wide revision remains unestablished. Provision the approved deployment subset in an isolated scratch directory. The public adapter stages visible data but still requires the accepted native input serializer, authorized deployment files, and assets.

From the ReLTEx repository root, use `environment` or `schema_org`. Prepare may be run independently to produce a gold-free input projection. The stage list prints the parameters required for each native command.

```console
python -B baselines/execute.py taxoexpan prepare --dataset environment --bundle BUNDLE --output VISIBLE_ENV
python -B baselines/execute.py taxoexpan prepare --dataset schema_org --bundle BUNDLE --output VISIBLE_SCHEMA
python -B baselines/stage.py taxoexpan environment
python -B baselines/stage.py taxoexpan schema_org
```

[Exact stage templates](../EXECUTION.md) list each dataset command. Render a plan before adding `--run`. To score an archived native output, export its six primary placement sets, assemble a verified evaluation bundle, and run the [harmonized evaluator](../README.md).

```console
python -B baselines/execute.py taxoexpan export --dataset environment --bundle BUNDLE --native NATIVE_EXPORT --output PLACEMENTS.json
python -B baselines/execute.py taxoexpan assemble --dataset environment --bundle BUNDLE --native PLACEMENTS.json --output REPLAY_BUNDLE
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE --output METRICS
```

Replace the dataset with `schema_org` for Schema.org. For Environment, pass the original ranking stream followed by the incremental stream. For Schema.org pass the complete ranking stream.

## Limits

Archived graph construction, case-sensitive FastText extraction, sampler, and checkpoint parity remain runtime prerequisites. The native launcher expects a scratch tree with the accepted prepared graph, paths, and distinct output directories. Older MAG-CS, smoke and alternative evaluation runs stay outside publication. [Redistribution and access](../ASSET_ACCESS.md).

## Model-facing input preparation

Prepare the native `development/` and `full_seed/` graph directories with `native_prepare.py taxoexpan --dataset DATASET --bundle BUNDLE --output NATIVE`. The output includes all five files per partition and keeps the accepted node and edge order. Mount the matching vectors and legacy graph runtime separately.

[Dependency closure and access](../DEPENDENCY_CLOSURE.md).
