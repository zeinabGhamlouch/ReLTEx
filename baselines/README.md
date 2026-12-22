# ReLTEx Baseline Reproduction

This directory contains the experimental configurations, input preparation scripts, prediction adapters, and evaluation code for the baselines evaluated on SemEval-2016 Environment and Schema.org.

## Baselines

- [TaxoExpan](taxoexpan/README.md)
- [TEMP](temp/README.md)
- [TaxoBell](taxobell/README.md)
- [CodeTaxo](codetaxo/README.md)
- [Taxoria](taxoria/README.md)

TaxoExpan, TEMP, TaxoBell, and CodeTaxo attach candidates from the same Mistral:7B candidate pools used by ReLTEx before classifier validation. Taxoria generates its own candidates independently.

## Experimental Setup

For each dataset, the same mask is used across six experimental rounds. Performance is evaluated using exact Recall, SoftRecall, and overall Wu–Palmer similarity. Results are reported as means and sample standard deviations across rounds.

SoftRecall uses a cosine similarity threshold of 0.85 and considers only predictions placed under the gold parent.

## Reported Results

To verify the reported results and generate the corresponding CSV and LaTeX tables, run the following command from the repository root using Python 3.11 or later:

```console
python -B baselines/evaluate.py saved --output baseline-saved-results
```

No external models or dependencies are required for this step.

## Replay Evaluation

To evaluate saved predictions, use the corresponding replay bundle and BGE model:

```console
python -B baselines/evaluate.py placements --bundle REPLAY_BUNDLE --snapshot BGE_SNAPSHOT --output baseline-placement-results
```

The evaluation uses 52 gold relations for Environment and 184 for Schema.org in each round.

## Running the Baselines

Follow the instructions in each baseline's directory.

- [Data and External Resources](ASSET_ACCESS.md)
- [Baseline Execution](EXECUTION.md)

The saved results and prediction evaluation have been verified for both datasets. Full end-to-end reruns using the packaged execution scripts have not yet been verified.

## Tests

```console
python -B -m unittest discover -s baselines/tests -v
```

Tests requiring external experimental artifacts are skipped when these artifacts are unavailable.
