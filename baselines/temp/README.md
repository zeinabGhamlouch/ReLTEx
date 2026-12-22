# TEMP

Liu et al., TEMP: Taxonomy Expansion with Dynamic Margin Loss through Taxonomy-Paths (EMNLP 2021). [Upstream source](https://github.com/liu-zichen/TEMP).

The reported TEMP-BERT (No Definition) variant uses the local query-to-root serializer, full visible DAG routes, maximum route logits per parent, and stable ID ties. Select the earliest visible Hit@1 maximum, refit for 58 Environment or 71 Schema.org epochs, and retain the historical scheduler horizon.

Obtain the exact pretrained bert-base-uncased files and hashes from authorized deployment receipts, the native visible input serialization, and the deployed no-definition stages. The Schema.org path also needs the accepted tokenizer, numerical parity and development/refit receipts and inherited implementation/vendor modules. The recorded GPU was one RTX 3090.

## Runtime and execution

[protocol.json](protocol.json) contains the per-dataset parameters, exact entry-point digests, native CLI bindings, and offline runtime settings. The compared upstream pin is `490f87b8898d8d859ece99da00e2cae4f91c836e`. The sampled file hashes match. The historical repository-wide revision remains unestablished. Provision the approved deployment subset in an isolated scratch directory. The public adapter stages visible data but still requires the accepted native input serializer, authorized deployment files, and assets.

From the ReLTEx repository root, use `environment` or `schema_org`. Prepare may be run independently to produce a gold-free input projection. The stage list prints the parameters required for each native command.

```console
python -B baselines/execute.py temp prepare --dataset environment --bundle BUNDLE --output VISIBLE_ENV
python -B baselines/execute.py temp prepare --dataset schema_org --bundle BUNDLE --output VISIBLE_SCHEMA
python -B baselines/stage.py temp environment
python -B baselines/stage.py temp schema_org
```

[Exact stage templates](../EXECUTION.md) list each dataset command. Render a plan before adding `--run`. To score an archived native output, export its six primary placement sets, assemble a verified evaluation bundle, and run the [harmonized evaluator](../README.md).

```console
python -B baselines/execute.py temp export --dataset environment --bundle BUNDLE --native NATIVE_EXPORT --output PLACEMENTS.json
python -B baselines/execute.py temp assemble --dataset environment --bundle BUNDLE --native PLACEMENTS.json --output REPLAY_BUNDLE
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE --output METRICS
```

Replace the dataset with `schema_org` for Schema.org. Supply the native rankings JSONL or JSONL.gz stream.

## Limits

Exact author serializer and upstream-wide redistribution permission remain unresolved. Environment scripts use the deployed v2 development and v1 refit/inference updates. Schema.org uses Task 3c and Task 4 v2. Checkpoint bytes must be provisioned separately. Older definition experiments and smoke outputs stay external. [Redistribution and access](../ASSET_ACCESS.md).

## Model-facing input preparation

Prepare the exact model-facing JSON with `native_prepare.py temp --dataset DATASET --bundle BUNDLE --output NATIVE`. Schema.org also emits both ordered route inventories. Add `--prepared APPROVED_SCHEMA_INPUTS` to stage the original manifest by hash. Keep the native tokenizer and serializer dependencies in the separate runtime.

[Dependency closure and access](../DEPENDENCY_CLOSURE.md).
