# ReLTEx baseline reproduction

This package reproduces the baseline comparison for masked taxonomy expansion on SemEval-2016 Environment and Schema.org. It includes the experiment-specific configurations, visible-input and prediction adapters, and a shared evaluator.

| Baseline | Adaptation |
|---|---|
| [TaxoExpan](taxoexpan/README.md) | Visible-DAG refit and raw BIM top-1 attachment |
| [TEMP](temp/README.md) | BERT without definitions, using maximum route logits per parent |
| [TaxoBell](taxobell/README.md) | Label-only training with dense Bhattacharyya coefficient top-1 attachment |
| [CodeTaxo](codetaxo/README.md) | Five-shot CodeLlama with SimCSE retrieval and strict parent resolution |
| [Taxoria](taxoria/README.md) | Independent generation and semantic validation over the visible occurrence tree |

The four attachment baselines use the same frozen, pre-classifier Mistral:7B candidate pools as ReLTEx. The LLM-only condition retains the historical generation parent, and ReLTEx uses the saved acceptance decisions. Taxoria generates its own candidates. Its round numbers do not pair with the shared pools. Each dataset reuses one masked seed and gold reference across all six rounds. Keep the hidden relations outside preparation, training, and inference.

## Verify the reported results

Use Python 3.11 or later. This check uses the standard library and the included numerical reference. Run from the ReLTEx root and choose a new output directory.

```console
python -B baselines/evaluate.py saved --output baseline-saved-results
python -B -m unittest discover -s baselines -v
```

The evaluator verifies the reference hashes and reproduces the 84 round rows and 14 aggregates. It exports CSV and LaTeX. Two tests require controlled historical fixtures and skip in a code-only checkout.

## Replay evaluation from frozen predictions

Obtain the separately controlled replay bundle and the pinned [BGE snapshot](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a). Install the CPU evaluation dependencies in an isolated Python environment. The verified combination was NumPy 2.4.3, PyTorch 2.11.0+cpu, Transformers 5.4.0, and Sentence Transformers 5.3.0. Use the CPU build from the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and acquire the snapshot before switching to offline evaluation. Point `--snapshot` at the directory containing the pinned files. The evaluator checks the file inventory before loading the encoder. [Asset acquisition and access](ASSET_ACCESS.md)

```console
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE_SNAPSHOT --output baseline-placement-results
```

Exact Recall checks whether an emitted child has its gold parent. SoftRecall searches emitted children of that parent using normalized BGE cosine with an inclusive 0.85 threshold. Overall Wu–Palmer uses the best emitted parent for each exactly recovered child on the visible DAG. Missing exact children contribute zero. All three primary metrics divide by the fixed gold count of 52 or 184. The evaluator applies `strip().lower()` and deduplicates directed edges after attachment. Tables report means and sample standard deviations across six rounds. The published numerical reference and the CPU replay were verified for both datasets.

## Execute an adapted baseline

Use the method guides above to obtain the approved native runtime, inputs, and relevant model assets. The [stage templates](EXECUTION.md) list command bindings for both datasets. Use `environment` or `schema_org` and replace the placeholders with local paths.

```console
python -B baselines/native_prepare.py temp --dataset schema_org --bundle VISIBLE_BUNDLE --prepared APPROVED_PREPARED --output NATIVE_INPUTS
python -B baselines/stage.py temp schema_org
```

Use the stage command for the required step to render a launch plan. Add `--run` only after provisioning the compatible runtime. Use `execute.py METHOD export` to validate and convert native outputs to six normalized placement sets. See the method guide for the expected input format. The replay archive is evaluation-only. Native preparation requires a separate visible-input bundle.

Checkpoint-based inference requires the original checkpoint, tokenizer or encoder, and native runtime. A full rerun additionally needs the accepted development, refit, or generation inputs and runtime dependencies. The input serializers and archived-output adapters were verified. Clean-checkout model inference, training, and fresh generation were outside those checks. Exact recreation of the historical ReLTEx candidate generation and acceptance decisions remains unresolved. [Dependency closure](DEPENDENCY_CLOSURE.md)
