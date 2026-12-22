# CodeTaxo

Zeng et al., *CodeTaxo: Enhancing Taxonomy Expansion with Limited Examples via Code Language Prompts* (2024). [Upstream](https://github.com/QingkaiZeng/CodeTaxo-official)

Use five ordered demonstrations, supervised SimCSE retrieval, and the pinned CodeLlama-34B-Instruct model. The strict resolver keeps only valid query?parent placements. There is no refit.

Use [the configuration](protocol.json) for model revisions and run settings and [Asset access](../ASSET_ACCESS.md) for dependencies. The [stage commands](../EXECUTION.md#codetaxo) cover both datasets.

```console
python -B baselines/native_prepare.py codetaxo --bundle VISIBLE_BUNDLE --output JOINT_VISIBLE
python -B baselines/execute.py codetaxo export --dataset DATASET --bundle VISIBLE_BUNDLE --native NATIVE_EDGES --output PLACEMENTS.json
```

Set `DATASET` to `environment` or `schema_org`. Omit `--dataset` during preparation to build the joint input for both datasets. Export each dataset separately from the native resolver?s frozen edge JSON. To evaluate the frozen results, follow the [placement replay instructions](../README.md#replay-evaluation).
