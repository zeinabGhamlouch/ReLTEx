# Taxoria

Ghamlouch and Alam, Enriching Taxonomies Using Large Language Models. [Upstream source](https://github.com/zeinabGhamlouch/Taxoria).

Use the released parent-label-only prompt and marked-list parser with a single pass over original non-root occurrences, five requested children, original validation at cosine 0.90, and seed-protecting exact-name insertion. Generate six fresh rounds independently for each dataset. Round numbers do not pair with the historical candidate pools.

Use the accepted deployed runner, exact approved dataset config, MIT source with the original notice, Ollama 0.30.0 and the pinned quantized Mistral model, and the original BGE snapshot. The accepted runtime also requires its isolated Linux/Slurm, CUDA, and local Ollama preflight. Run one RTX 3090 per replicate. Budget roughly 40 minutes for the six Environment rounds and 2? hours for the six Schema.org rounds on that hardware.

## Runtime and execution

[protocol.json](protocol.json) contains the per-dataset parameters, exact entry-point digests, native CLI bindings, and offline runtime settings. The compared upstream pin is `bc6a1c26d1c1a5ee2390e0678ffffc9d77592b91`. The sampled file hashes match. The historical repository-wide revision remains unestablished. Provision the approved deployment subset in an isolated scratch directory. The public adapter stages visible data but still requires the accepted native input serializer, authorized deployment files, and assets.

From the ReLTEx repository root, use `environment` or `schema_org`. Prepare may be run independently to produce a gold-free input projection. The stage list prints the parameters required for each native command.

```console
python -B baselines/execute.py taxoria prepare --dataset environment --bundle BUNDLE --output VISIBLE_ENV
python -B baselines/execute.py taxoria prepare --dataset schema_org --bundle BUNDLE --output VISIBLE_SCHEMA
python -B baselines/stage.py taxoria environment
python -B baselines/stage.py taxoria schema_org
```

[Exact stage templates](../EXECUTION.md) list each dataset command. Render a plan before adding `--run`. To score an archived native output, export its six primary placement sets, assemble a verified evaluation bundle, and run the [harmonized evaluator](../README.md).

```console
python -B baselines/execute.py taxoria export --dataset environment --bundle BUNDLE --native NATIVE_EXPORT --output PLACEMENTS.json
python -B baselines/execute.py taxoria assemble --dataset environment --bundle BUNDLE --native PLACEMENTS.json --output REPLAY_BUNDLE
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE --output METRICS
```

Replace the dataset with `schema_org` for Schema.org. Supply all six completed native round directories in round order.

## Limits

The public adapter keeps the original runtime gates and uses saved completion manifests for export. The exact deployed runtime remains external. Hardware and library changes can alter fresh sampling despite deterministic per-occurrence seeds. Pilot data and raw journals remain outside publication. [Redistribution and access](../ASSET_ACCESS.md).

## Model-facing input preparation

Stage the native prepared input with `native_prepare.py taxoria --dataset DATASET --bundle BUNDLE --prepared APPROVED_NATIVE_INPUTS --output NATIVE`. The staging command accepts only the digest-pinned native files. Supply the actual seed bytes and authoritative occurrence metadata via the approved native directory. The regenerated frozen evaluation occurrence projection alone cannot replace those bytes.

[Dependency closure and access](../DEPENDENCY_CLOSURE.md).
