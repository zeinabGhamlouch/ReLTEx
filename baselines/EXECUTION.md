# Baseline Execution

Follow the preparation instructions in each baseline's README and obtain the required resources listed in [Data and External Resources](ASSET_ACCESS.md).

Replace uppercase placeholders with the corresponding local paths. By default, `stage.py` prints the execution command. Add `--run` to execute it. Use a separate output directory for each run.

To evaluate exported predictions against the reference results, prepare a replay bundle:

```console
python -B baselines/execute.py METHOD assemble --dataset DATASET --bundle FULL_BUNDLE --native PLACEMENTS.json --output REPLAY_BUNDLE
```

Then follow the [evaluation instructions](README.md#replay-evaluation).

`FULL_BUNDLE` must contain the corresponding experimental inputs and reference artifacts.

## TaxoExpan

### environment

```console
python -B baselines/stage.py taxoexpan environment development --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan environment refit --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan environment inference --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan environment incremental --runtime RUNTIME --python PYTHON
```

### schema_org

```console
python -B baselines/stage.py taxoexpan schema_org development --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan schema_org refit --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan schema_org fixture --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan schema_org inference --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan schema_org reference-scorer --runtime RUNTIME --python PYTHON
python -B baselines/stage.py taxoexpan schema_org verify-inference --runtime RUNTIME --python PYTHON
```

## TEMP

### environment

```console
python -B baselines/stage.py temp environment development --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind snapshot=SNAPSHOT --bind visible=VISIBLE
python -B baselines/stage.py temp environment refit --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind dev_config=DEV_CONFIG --bind development=DEVELOPMENT --bind output=OUTPUT --bind snapshot=SNAPSHOT --bind visible=VISIBLE
python -B baselines/stage.py temp environment inference --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind refit=REFIT --bind visible=VISIBLE
```

### schema_org

```console
python -B baselines/stage.py temp schema_org development --runtime RUNTIME --python PYTHON --bind output=OUTPUT
python -B baselines/stage.py temp schema_org refit --runtime RUNTIME --python PYTHON --bind output=OUTPUT
python -B baselines/stage.py temp schema_org inference --runtime RUNTIME --python PYTHON --bind output=OUTPUT --bind refit=REFIT
```

## TaxoBell

### environment

```console
python -B baselines/stage.py taxobell environment development --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind snapshot=SNAPSHOT
python -B baselines/stage.py taxobell environment refit --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind snapshot=SNAPSHOT
python -B baselines/stage.py taxobell environment inference --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind snapshot=SNAPSHOT
```

### schema_org

```console
python -B baselines/stage.py taxobell schema_org development --runtime RUNTIME --python PYTHON --bind deployment=DEPLOYMENT --bind output=OUTPUT --bind snapshot=SNAPSHOT --bind tokenizer=TOKENIZER
python -B baselines/stage.py taxobell schema_org refit --runtime RUNTIME --python PYTHON --bind deployment=DEPLOYMENT --bind development=DEVELOPMENT --bind output=OUTPUT --bind snapshot=SNAPSHOT --bind task4=TASK4 --bind tokenizer=TOKENIZER
python -B baselines/stage.py taxobell schema_org inference --runtime RUNTIME --python PYTHON --bind deployment=DEPLOYMENT --bind development=DEVELOPMENT --bind output=OUTPUT --bind receipt=RECEIPT --bind refit=REFIT --bind snapshot=SNAPSHOT --bind task4=TASK4 --bind tokenizer=TOKENIZER
```

## CodeTaxo

Run these stages once for the joint bundle, then export placements for each dataset.

```console
python -B baselines/stage.py codetaxo environment inference --runtime RUNTIME --python PYTHON --bind bundle=BUNDLE --bind encoder_manifest=ENCODER_MANIFEST --bind model=MODEL --bind model_manifest=MODEL_MANIFEST --bind output=OUTPUT --bind prompts=PROMPTS --bind rankings=RANKINGS --bind smoke_db=SMOKE_DB --bind smoke_timing=SMOKE_TIMING --bind tokenizer=TOKENIZER --bind tokenizer_manifest=TOKENIZER_MANIFEST
python -B baselines/stage.py codetaxo environment freeze --runtime RUNTIME --python PYTHON --bind bundle=BUNDLE --bind encoder_manifest=ENCODER_MANIFEST --bind frozen=FROZEN --bind model_manifest=MODEL_MANIFEST --bind output=OUTPUT --bind prompts=PROMPTS --bind rankings=RANKINGS --bind smoke_db=SMOKE_DB --bind smoke_timing=SMOKE_TIMING --bind tokenizer_manifest=TOKENIZER_MANIFEST
python -B baselines/stage.py codetaxo environment verify --runtime RUNTIME --python PYTHON --bind bundle=BUNDLE --bind encoder_manifest=ENCODER_MANIFEST --bind frozen=FROZEN --bind model_manifest=MODEL_MANIFEST --bind output=OUTPUT --bind prompts=PROMPTS --bind rankings=RANKINGS --bind smoke_db=SMOKE_DB --bind smoke_timing=SMOKE_TIMING --bind tokenizer_manifest=TOKENIZER_MANIFEST
```

## Taxoria

Repeat for rounds 1-6.


### environment

```console
python -B baselines/stage.py taxoria environment inference --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind round=1
```

### schema_org

```console
python -B baselines/stage.py taxoria schema_org inference --runtime RUNTIME --python PYTHON --bind config=CONFIG --bind output=OUTPUT --bind round=1
```
