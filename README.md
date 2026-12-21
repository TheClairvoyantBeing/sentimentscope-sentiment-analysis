# SentimentScope: Fine-Tuned BERT Sentiment Analysis

Binary sentiment classification on the Stanford IMDB Large Movie Review dataset (50k reviews), implemented in PyTorch by fine-tuning a pretrained bidirectional **`bert-base-uncased`** encoder with pad-masked mean pooling.

## Problem Statement

Classify movie reviews as **Positive (`1`)** or **Negative (`0`)** using a reproducible PyTorch + Hugging Face `transformers` fine-tuning pipeline with subword tokenization, mixed-precision training, and batch inference via a saved checkpoint.

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Deep Learning | PyTorch (`nn.Module`, `DataLoader`, `AdamW`, `CosineAnnealingLR`, CUDA AMP) |
| Backbone & Tokenizer | Hugging Face `transformers` (`bert-base-uncased`, `MAX_LENGTH=256`) |
| Data & Metrics | `pandas`, `numpy`, `matplotlib`, `tqdm` |
| Environment | Jupyter Notebook (`SentimentScope_starter.ipynb`, Python 3.10+) |

## Model Architecture & Training Configuration

> **Implementation Note:** In `SentimentScope_starter.ipynb`, the classifier class retains the starter name `DemoGPT` for notebook compatibility, but it wraps pretrained bidirectional **`AutoModel.from_pretrained("bert-base-uncased")`** rather than a decoder-style GPT trained from scratch. Earlier cells defining `AttentionHead`, `MultiHeadAttention`, `FeedForward`, and `Block` are standalone educational scratch implementations (shape-tested only) and are **unused** by the fine-tuned model.

| Hyperparameter / Setting | Value (from notebook) |
| :--- | :--- |
| Pretrained Backbone | `bert-base-uncased` (bidirectional Transformer encoder) |
| Encoder Depth / Width | `12` layers, `12` attention heads, `head_size = 64`, `d_embed = 768` |
| Sequence Length (`MAX_LENGTH`) | `256` tokens (`pad-masked` mean pooling across non-padding tokens) |
| Vocabulary Size | `30,522` (`bert-base-uncased` WordPiece) |
| Classification Head | `Dropout(0.2)` → `Linear(768 -> 2)` |
| Batch Size | `16` |
| Optimizer & Learning Rate | `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`) |
| Scheduler & Stability | `CosineAnnealingLR` (`T_max = 2`), gradient clipping (`max_norm = 1.0`), CUDA AMP |
| Epochs | `2` (`sentimentscope_best.pt` saved on best validation accuracy) |
| Checkpoint Loading | `torch.load(..., map_location=..., weights_only=True)` |

## Recorded Evaluation Results

From the executed IMDB run (before stripping notebook outputs for clean version control):

| Metric | Value |
| :--- | :--- |
| Epoch 1 Avg Train Loss / Val Accuracy | `0.2835` / `91.28%` |
| Epoch 2 Avg Train Loss / Val Accuracy | `0.1427` / `92.32%` |
| **Test Accuracy** | **`91.57%`** |

Sample unseen inference outputs from that run:
- `[Positive | 99.76%]` *"An absolute masterpiece! The performances were deeply moving and the cinematography was breathtaking."*
- `[Negative | 99.87%]` *"Complete waste of time. The plot made no sense and the dialogue felt painfully robotic."*

*Note: Notebook outputs and execution counts are stripped in version control and enforced by CI.*

## Reproducible Setup & Run

```bash
pip install -r requirements.txt
```

1. Download `aclImdb_v1.tar.gz` from the [Stanford IMDB dataset page](https://ai.stanford.edu/~amaas/data/sentiment/) and place it in the project root (the notebook extracts it outside the repo to `/tmp/sentimentscope-data`).
2. Open `SentimentScope_starter.ipynb` and run all cells top-to-bottom (CUDA GPU recommended).

## Batch Inference

After training saves `sentimentscope_best.pt`, run `SentimentPredictor` on unseen reviews (loads weights with `weights_only=True` and returns label + softmax confidence):

```python
predictor = SentimentPredictor("sentimentscope_best.pt")
results = predictor.predict([
    "An absolute masterpiece! The performances were deeply moving.",
    "Complete waste of time. The plot made no sense."
])
for r in results:
    print(f"[{r['label']} | {r['confidence']:.2%}] {r['text']}")
```

## License

MIT License — see [LICENSE](LICENSE).
