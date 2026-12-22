# CodeTaxo

Zeng et al., CodeTaxo: Enhancing Taxonomy Expansion with Limited Examples via Code Language Prompts (2024). [Upstream source](https://github.com/QingkaiZeng/CodeTaxo-official).

Use five ordered demonstrations, supervised SimCSE label-only cosine top-50% selection with the root retained, CodeLlama-34B-Instruct at the recorded revision, and strict parent and query resolution. Both datasets run in the same Task 5c production invocation. CodeTaxo uses no refit.

Acquire the CodeLlama checkpoint and tokenizer under their model terms, vLLM 0.8.5 V0, the sealed prompt and ranking inventories, the smoke receipts, and the released prompt dependency through authorized access. The reference workload took about six hours on two H100s.

## Runtime and execution

[protocol.json](protocol.json) contains the per-dataset parameters, exact entry-point digests, native CLI bindings, and offline runtime settings. The compared upstream pin is `9b0c79d660886cd92e164b125a434f93ff6340aa`. The sampled file hashes match. The historical repository-wide revision remains unestablished. Provision the approved deployment subset in an isolated scratch directory. The public adapter stages visible data but still requires the accepted native input serializer, authorized deployment files, and assets.

From the ReLTEx repository root, use `environment` or `schema_org`. Prepare may be run independently to produce a gold-free input projection. The stage list prints the parameters required for each native command.

```console
python -B baselines/execute.py codetaxo prepare --dataset environment --bundle BUNDLE --output VISIBLE_ENV
python -B baselines/execute.py codetaxo prepare --dataset schema_org --bundle BUNDLE --output VISIBLE_SCHEMA
python -B baselines/stage.py codetaxo environment
python -B baselines/stage.py codetaxo schema_org
```

[Exact stage templates](../EXECUTION.md) list each dataset command. Render a plan before adding `--run`. To score an archived native output, export its six primary placement sets, assemble a verified evaluation bundle, and run the [harmonized evaluator](../README.md).

```console
python -B baselines/execute.py codetaxo export --dataset environment --bundle BUNDLE --native NATIVE_EXPORT --output PLACEMENTS.json
python -B baselines/execute.py codetaxo assemble --dataset environment --bundle BUNDLE --native PLACEMENTS.json --output REPLAY_BUNDLE
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE --output METRICS
```

Replace the dataset with `schema_org` for Schema.org. Supply the frozen resolver edge JSON for the chosen dataset.

## Limits

The precise historical SimCSE snapshot still requires acquisition evidence. Approved prompt-token files support bypassing prompt regeneration if all existing binding checks pass. The released prompt text and derivative implementation remain external. Only successful strict resolver placements leave the native ledger. [Redistribution and access](../ASSET_ACCESS.md).

## Model-facing input preparation

Prepare the joint graph-loader input with `native_prepare.py codetaxo --bundle BUNDLE --output JOINT_VISIBLE`. It regenerates both accepted dataset JSON payloads and a portable manifest carrying their hashes. The native CPU check exercised both graph inputs, five-shot message construction and strict resolution with fixture rankings. It did not regenerate the historical SimCSE rankings.

[Dependency closure and access](../DEPENDENCY_CLOSURE.md).
