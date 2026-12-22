# ReLTEx baseline reproduction

This package contains configurations, input preparation, prediction adapters, and evaluation for masked taxonomy expansion on SemEval-2016 Environment and Schema.org.

- [TaxoExpan](taxoexpan/README.md), [TEMP](temp/README.md), [TaxoBell](taxobell/README.md), and [CodeTaxo](codetaxo/README.md) attach candidates from the same historical Mistral:7B pools used by ReLTEx, before classifier validation.
- [Taxoria](taxoria/README.md) generates its own candidates. Its rounds are independent of the shared pools.

Each dataset uses one fixed mask across six rounds. The evaluator measures exact parent?child recall, SoftRecall under the gold parent, and overall Wu?Palmer similarity on the visible DAG. Results are means and sample standard deviations across rounds. Keep the hidden relations outside preparation, training, and inference.

## Verify the reported results

From the repository root, use Python 3.11 or later and choose a new output directory. No model or external dependency is needed for these checks.

```console
python -B baselines/evaluate.py saved --output baseline-saved-results
python -B -m unittest discover -s baselines/tests -v
```

The evaluator verifies the 84 saved round rows and 14 aggregates and writes CSV and LaTeX tables. Two tests require the separate full fixture bundle and skip when it is unavailable.

## Replay evaluation

Obtain the authorized replay bundle and pinned BGE snapshot described in [Asset access](ASSET_ACCESS.md). The verified CPU environment used NumPy 2.4.3, PyTorch 2.11.0+cpu, Transformers 5.4.0, and Sentence Transformers 5.3.0.

```console
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE_SNAPSHOT --output baseline-placement-results
```

Placement replay was verified for both datasets. It uses all 52 Environment or 184 Schema.org gold relations per round. SoftRecall uses cosine ? 0.85 and only predictions placed under the gold parent.

## Run a baseline

Use the method guides above for native input preparation and prediction export, and [Execution](EXECUTION.md) for stage commands. Native runs require a separate visible-input bundle, compatible upstream source, the experiment-specific runtime, and model assets. Checkpoint inference also needs the accepted weights where applicable. The native input serializers and archived-output adapters were verified. End-to-end native inference, refitting, and fresh generation remain unverified. The exact historical ReLTEx generation and classifier settings are unresolved.
