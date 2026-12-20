# SentimentScope: Transformer-Based Sentiment Analysis

A PyTorch implementation of a decoder-style Transformer (`DemoGPT`) adapted from scratch for binary sentiment classification on the Stanford IMDB Large Movie Review dataset.

## Problem Statement

Classify movie reviews as **Positive (`1`)** or **Negative (`0`)** using a lightweight, custom-trained Transformer architecture with subword tokenization, without relying on large opaque APIs.

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Deep Learning | PyTorch (`nn.Module`, `DataLoader`, `AdamW`, `CosineAnnealingLR`) |
| Tokenization | Hugging Face `transformers` (`bert-base-uncased`, `MAX_LENGTH=128`) |
| Data & Metrics | `pandas`, `numpy`, `matplotlib` |
| Environment | Jupyter Notebook (`SentimentScope_starter.ipynb`, Python 3.10+) |

## Model Architecture (`DemoGPT`)

- **Embeddings:** Token + learned positional embeddings (`d_embed = 128`, `context_size = 128`)
- **Encoder/Decoder Stack:** 4 Transformer `Block`s (`4` attention heads, `head_size = 32`, `GELU` FFN, `LayerNorm`, `dropout = 0.1`)
- **Classification Head:** Mean pooling across the sequence dimension (`torch.mean(x, dim=1)`) -> Linear (`128 -> 2`)
- **Training:** `CrossEntropyLoss`, `AdamW` (`lr = 3e-4`, `weight_decay = 0.01`), `CosineAnnealingLR`, gradient clipping (`max_norm = 1.0`), best-checkpoint saving (`sentimentscope_best.pt`)

## Reproducible Setup & Run

```bash
pip install -r requirements.txt
```

1. Download `aclImdb_v1.tar.gz` from the [Stanford IMDB dataset page](https://ai.stanford.edu/~amaas/data/sentiment/) and place it in the project root (the notebook extracts it outside the repo to `/tmp/sentimentscope-data`).
2. Open `SentimentScope_starter.ipynb` and run all cells top-to-bottom (CUDA GPU recommended).

## Evaluation & Batch Inference

After training saves `sentimentscope_best.pt`, run `SentimentPredictor` on batches of unseen reviews (outputs class label + softmax confidence):

```python
predictor = SentimentPredictor("sentimentscope_best.pt")
results = predictor.predict([
    "An absolute masterpiece! The performances were deeply moving.",
    "Complete waste of time. The plot made no sense."
])
for r in results:
    print(f"[{r['label']} | {r['confidence']:.2%}] {r['text']}")
```

*Note: Notebook outputs are intentionally kept stripped for clean version control.*

## License

MIT License — see [LICENSE](LICENSE).
