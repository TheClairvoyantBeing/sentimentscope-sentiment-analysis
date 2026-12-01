# SentimentScope: Transformer-Based Sentiment Analysis

A PyTorch implementation of a decoder-style Transformer (`DemoGPT`) adapted for binary sentiment classification on the IMDB movie reviews dataset.

## Overview

In this project, I build, train, and evaluate **SentimentScope** from scratch to classify movie reviews as **Positive (`1`)** or **Negative (`0`)**:
- **Dataset**: Stanford IMDB Large Movie Review Dataset (`aclImdb_v1.tar.gz` — 25,000 training reviews split 90/10 into 22,500 train and 2,500 validation samples, plus 25,000 held-out test reviews).
- **Tokenization**: Hugging Face `AutoTokenizer` (`bert-base-uncased` subword tokenizer, `MAX_LENGTH = 128`).
- **Model Architecture (`DemoGPT`)**:
  - Token + Positional Embeddings (`d_embed = 128`, `context_size = 128`)
  - 4 stacked Transformer `Block`s (`4` attention heads per block, `head_size = 32`, `GELU` feed-forward, `LayerNorm`, `dropout = 0.1`)
  - **Mean pooling** across the sequence dimension (`torch.mean(x, dim=1)`)
  - **Linear classification head** (`d_embed -> 2`)
- **Training**: `CrossEntropyLoss`, `AdamW` (`lr = 3e-4`, `weight_decay = 0.01`), `CosineAnnealingLR`, gradient clipping (`max_norm = 1.0`), and automatic best-checkpoint saving (`sentimentscope_best.pt`).
- **Inference**: `SentimentPredictor` class to load `sentimentscope_best.pt` and run batch sentiment predictions with confidence scores.

## Repository Structure

```text
.
├── SentimentScope_starter.ipynb   # Main notebook (EDA, Dataset/DataLoader, DemoGPT, training, evaluation, inference)
├── README.md                      # Project documentation
└── .gitignore                     # Excludes raw datasets, checkpoints, and cache files
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install torch transformers pandas numpy matplotlib
   ```
2. **Download the IMDB dataset**:
   Place `aclImdb_v1.tar.gz` from the [Stanford IMDB dataset page](https://ai.stanford.edu/~amaas/data/sentiment/) in the project root (the notebook extracts it to `/tmp/sentimentscope-data` outside the repo).
3. **Run the notebook**:
   Open `SentimentScope_starter.ipynb` in Jupyter and run all cells top-to-bottom. A CUDA-capable GPU is recommended for training.

## Batch Inference Example

After training completes and `sentimentscope_best.pt` is saved:

```python
predictor = SentimentPredictor("sentimentscope_best.pt")
results = predictor.predict([
    "An absolute masterpiece! The performances were deeply moving.",
    "Complete waste of time. The plot made no sense."
])
for r in results:
    print(f"[{r['label']} | {r['confidence']:.2%}] {r['text']}")
```
