\# Human Evaluation



This directory contains the human evaluation samples, individual annotations, and evaluation scripts for SemEval-2016 Environment and Schema.org.



\## Data



\- `semeval\_env/`: Human evaluation samples for SemEval-2016 Environment.

\- `schema\_org/`: Human evaluation samples for Schema.org.

\- `results/`: Individual annotations from three annotators, evaluation scripts, and aggregated results.



\## Evaluation



The final label for each criterion is determined by majority voting across the three annotators. Novel enrichment requires positive majority votes for hierarchical correctness, granularity correctness, and non-redundancy.



Inter-annotator agreement is measured using Fleiss' kappa.



The 95% confidence intervals are computed using parent-cluster bootstrap resampling with 10,000 iterations and a random seed of 42. Parent clusters are identified by their full taxonomy paths, and confidence intervals are obtained from the 2.5th and 97.5th percentiles of the bootstrap distributions.



\## Reproducing the Results



Install the required dependencies:



```bash

pip install numpy pandas

```



Run the following commands from the repository root:



```bash

python human\_eval\_samples/results/compute\_majority\_vote.py

python human\_eval\_samples/results/fleiss\_kappa\_overall.py

python human\_eval\_samples/results/calculate\_confidence.py

```



The majority-vote results and confidence intervals are saved in `results/majority\_vote/`. Fleiss' kappa is printed to the console.



\## Results



\- `majority\_vote\_detailed.csv`: Individual and majority votes for each criterion.

\- `majority\_vote\_summary.csv`: Aggregated results by dataset, model, and criterion, as well as overall results.

\- `confidence\_intervals.csv`: Scores and corresponding 95% confidence intervals.

