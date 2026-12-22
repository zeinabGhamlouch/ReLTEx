# Data and External Resources

## Datasets

- **SemEval-2016 Environment:** [TExEval-2 data and tools](https://alt.qcri.org/semeval2016/task13/index.php?id=data-and-tools).
- **Schema.org:** [Schema.org vocabulary](https://schema.org/), licensed under [CC BY-SA 3.0](https://schema.org/docs/terms.html).

The frozen candidate pools, predictions, and evaluation references are not currently distributed in this package due to unresolved redistribution permissions.

## Baseline Implementations

| Baseline | Original implementation |
|---|---|
| TaxoExpan | [GitHub](https://github.com/mickeysjm/TaxoExpan) |
| TEMP | [GitHub](https://github.com/liu-zichen/TEMP) |
| TaxoBell | [GitHub](https://github.com/sahilmishra0012/TaxoBell) |
| CodeTaxo | [GitHub](https://github.com/QingkaiZeng/CodeTaxo-official) |
| Taxoria | [GitHub](https://github.com/zeinabGhamlouch/Taxoria) |

Upstream implementations are not included and remain subject to their respective licensing terms. Verified source revisions are provided in the corresponding `protocol.json` files where available.

## External Models and Dependencies

| Method | Required resources |
|---|---|
| TaxoExpan | [FastText embeddings](https://fasttext.cc/docs/en/crawl-vectors.html), DGL 0.4, PyTorch 1.4.0 |
| TEMP | [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) |
| TaxoBell | BERT-based models and BC scoring runtime |
| CodeTaxo | [CodeLlama-34B-Instruct](https://huggingface.co/codellama/CodeLlama-34b-Instruct-hf), [SimCSE](https://huggingface.co/princeton-nlp/sup-simcse-bert-base-uncased) |
| Taxoria | [Mistral-7B-Instruct](https://ollama.com/library/mistral:7b-instruct-v0.3-q4_K_M), [BGE-small-en](https://huggingface.co/BAAI/bge-small-en/tree/2275a7bdee235e9b4f01fa73aa60d3311983cfea) |
| SoftRecall evaluation | [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) |

See the individual baseline directories and [execution instructions](EXECUTION.md) for experimental configurations and additional dependencies.
