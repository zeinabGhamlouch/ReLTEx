# Adaptive Stopping Ablation

This experiment investigates the impact of adaptive stopping in ReLTEx on the SemEval-2016 Environment taxonomy using Mistral:7B.

Adaptive stopping is disabled while retaining classifier-based validation and the maximum expansion depth. The resulting taxonomy contains 6,492 nodes.

## Files

- `no_stopping_tree.json`: Expanded taxonomy without adaptive stopping.
- `lite_results/`: Aggregate LITE evaluation results using Llama3.2, Qwen3, and DeepSeek-R1.

Scores are aggregated over valid judgments. The ablation uses the structured LITE evaluation protocol, which differs from the historical evaluation protocol.
