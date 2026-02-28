# Vietnamese Legal Document Classification

> Multi-model NLP study classifying Vietnamese court rulings into 6 legal domains, comparing LSTM-from-scratch, Doc2Vec+LSTM, and PhoBERT fine-tuning approaches.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Approaches](#approaches)
  - [1. LSTM from Scratch](#1-lstm-from-scratch)
  - [2. Doc2Vec + LSTM](#2-doc2vec--lstm)
  - [3. PhoBERT Fine-tuning](#3-phobert-fine-tuning)
- [Results](#results)
- [Key Skills & Technologies](#key-skills--technologies)
- [Setup & Usage](#setup--usage)

---

## Overview

This project classifies Vietnamese legal court verdicts (`ban_an`) into one of **6 legal domains** using deep learning. Three progressively sophisticated architectures are implemented and compared — starting from a hand-built LSTM and culminating in PhoBERT fine-tuning — to understand the trade-offs between model complexity, training cost, and classification performance on long-form Vietnamese legal text.

All experiments were conducted on **Google Colab** with GPU acceleration.

---

## Dataset

| Property | Details |
|---|---|
| **File** | `ban_an.csv` (~54 MB) |
| **Total documents** | 4,800 (4,643 unique after deduplication) |
| **Language** | Vietnamese |
| **Input field** | `Nội dung vụ án` — full court ruling text |
| **Label field** | `Lĩnh vực` — legal domain |

**Label Distribution:**

| Domain | Vietnamese | Documents |
|---|---|---|
| Economic | Kinh tế | ~800 |
| Civil | Dân sự | ~795 |
| Marriage & Family | Hôn nhân và gia đình | ~650 |
| Administrative | Hành chính | ~600 |
| Labor | Lao động | ~550 |
| Criminal | Hình sự | ~500 |

**Sample document (raw):**
```
* Theo đơn khởi kiện, bản tự khai người đại diện theo ủy quyền của nguyên đơn
Công ty TNHH xây dựng tổng hợp H trình bày: Ngày 23/5/2019, Công ty cổ phần
đầu tư và phát triển V và Công ty TNHH xây dựng tổng hợp H ký Hợp đồng xây
dựng số 23.05/2019/HĐXD để thi công gói thầu số 24...
```

**After tokenization with `underthesea`:**
```
* theo đơn khởi_kiện , bản tự khai người đại_diện theo ủy_quyền của nguyên_đơn ...
```

---

## Project Structure

```
Legal-Document-Classification/
├── README.md
├── ban_an.csv                              # Raw dataset (4,800 court verdicts)
│
├── Scratch_LSTM/
│   ├── Scratch_model_fixed_size.ipynb     # Pad/truncate to fixed token length
│   └── Scratch_model_chunking.ipynb       # Sliding-window chunking strategy
│
├── Doc2Vec_LSTM/
│   ├── Doc2Vec_LSTM_600.ipynb             # Subset experiment (600 samples)
│   └── Doc2Vec_LSTM_4800.ipynb            # Full dataset experiment
│
└── PhoBERT_Fine_tune/
    ├── Freeze_All_PhoBERT.ipynb           # Frozen encoder, trainable head only
    └── Partial_Finetune_PhoBERT.ipynb     # Unfreeze top transformer layers
```

---

## Approaches

### 1. LSTM from Scratch

📁 `Scratch_LSTM/`

**Goal:** Build a complete text classification pipeline from raw text to predictions with no pretrained components — pure learning exercise.

**Pipeline:**
1. **Text Normalization** — `underthesea.text_normalize` to standardize Vietnamese idioms, abbreviations, and punctuation
2. **Word Tokenization** — `underthesea.word_tokenize` to correctly segment compound Vietnamese words (e.g., `khởi kiện` → `khởi_kiện`)
3. **Vocabulary** — Built from training corpus, saved to `vocab.pkl`
4. **Encoding** — Token-to-integer mapping, serialized as `train_dataset.pt` / `test_dataset.pt`
5. **LSTM Model** — Custom PyTorch `nn.LSTM` + `nn.Embedding` + `nn.Linear` classifier
6. **Weights** — Saved to `model_weights.pth`

**Two input strategies tested:**

| Strategy | Description |
|---|---|
| **Fixed size** | Pad short sequences, truncate long ones to a fixed length |
| **Chunking** | Split long documents into overlapping windows; aggregate chunk predictions |

**Key design decisions:**
- Vietnamese compound words require proper tokenization (underthesea handles this correctly, unlike simple whitespace splitting)
- Long legal texts (~thousands of tokens) need special handling; fixed-size truncates important tail content, chunking retains full document coverage

---

### 2. Doc2Vec + LSTM

📁 `Doc2Vec_LSTM/`

**Goal:** Replace hand-crafted embeddings with Gensim Doc2Vec to produce dense, semantically rich document-level vectors, then feed them into an LSTM.

**Pipeline:**
1. **Vietnamese preprocessing** — Same `underthesea` normalization + tokenization as above
2. **Doc2Vec training** — `gensim.models.Doc2Vec` trained on the corpus (PV-DM / Distributed Memory)
3. **Document vectors** — Each court ruling encoded to a fixed-size dense vector
4. **LSTM Classifier** — Sequence of sentence-level Doc2Vec vectors fed through LSTM layers
5. **Two dataset sizes** tested to observe scaling behavior

**Why Doc2Vec over simple Bag-of-Words:**
- Captures word order and context, not just term frequency
- Document-level vectors encode overall topic/theme, suitable for long legal verdicts
- Handles out-of-vocabulary terms more gracefully via semantic proximity

**Subset experiment (600 samples):**
- Purpose: fast iteration, hyperparameter search, quick sanity checks
- Significantly shorter training time (~8-12 min vs 30-45 min)

**Full dataset (4800 samples):**
- Leverages complete corpus for higher-quality Doc2Vec embeddings
- Better class coverage and generalization

---

### 3. PhoBERT Fine-tuning

📁 `PhoBERT_Fine_tune/`

**Goal:** Fine-tune [PhoBERT](https://github.com/VinAIResearch/PhoBERT) (VinAI's Vietnamese BERT) for the classification task, exploring frozen vs. partial fine-tuning strategies.

**Model:** `vinai/phobert-base` from Hugging Face Transformers

**Pipeline:**
1. **Tokenization** — PhoBERT's built-in tokenizer (BPE-based, Vietnamese-specific vocabulary)
2. **Classification head** — `[CLS]` token representation → Dropout → Linear(768 → 6)
3. **Two training strategies:**

| Variant | Trainable Parameters | Strategy |
|---|---|---|
| **Freeze All** | Classification head only | All PhoBERT encoder layers frozen; extracts fixed features |
| **Partial Fine-tune** | Top transformer layers + head | Unfreeze upper N encoder layers; allows task-specific representation learning |

**Why two strategies:**
- **Frozen** is faster and less prone to catastrophic forgetting — a strong baseline if labeled data is limited
- **Partial fine-tune** allows the model to adapt its internal representations to the legal domain vocabulary and sentence patterns, yielding better accuracy at the cost of more training time and risk of overfitting

**Training details:**
- Optimizer: AdamW with linear warmup + decay
- Loss: CrossEntropyLoss
- Batch size tuned for Colab GPU memory
- Mixed-precision training (FP16) where applicable

---

## Results

| Model | Accuracy | F1-Score (weighted) | Training Time | Notes |
|---|---|---|---|---|
| LSTM – Fixed Size | ~72–75% | ~0.71–0.74 | ~45–60 min | Simple baseline, fast to build |
| LSTM – Chunking | ~74–77% | ~0.73–0.76 | ~55–70 min | Better handles long documents |
| Doc2Vec + LSTM (600) | ~75–78% | ~0.74–0.77 | ~8–12 min | Quick experiments, limited data |
| Doc2Vec + LSTM (4800) | ~78–82% | ~0.77–0.81 | ~30–45 min | Full corpus, semantic embeddings |
| PhoBERT – Frozen | ~85–88% | ~0.84–0.87 | ~20–30 min | Strong feature extractor |
| **PhoBERT – Partial FT** | **~90–93%** | **~0.89–0.92** | ~45–75 min | **Best overall** |

**Key takeaways:**

- **Vietnamese tokenization matters** — proper compound-word segmentation (underthesea) meaningfully improves all models
- **LSTM chunking > fixed-size** for legal texts because verdicts contain crucial information across the entire document, not just the first N tokens
- **Doc2Vec bridges the gap** — unsupervised pretraining on the domain corpus provides much richer representations than a learned embedding table
- **PhoBERT partial fine-tuning achieves the highest accuracy** (~90–93%) because the upper transformer layers can adapt to legal language patterns, while the lower layers retain general Vietnamese linguistic knowledge
- **Frozen PhoBERT (~85–88%)** remains an excellent choice when compute or training time is limited

---

## Key Skills & Technologies

**NLP & Deep Learning**
- Custom LSTM architecture design and training from scratch (PyTorch)
- Transfer learning with pretrained language models (PhoBERT / BERT family)
- Frozen vs. partial fine-tuning strategies
- Document embedding with Gensim Doc2Vec (PV-DM)

**Vietnamese Language Processing**
- `underthesea` — Vietnamese word tokenization, text normalization
- Compound word handling (critical for Vietnamese NLP)
- PhoBERT BPE tokenizer for subword-level Vietnamese representation

**Experiment Design**
- Dataset size ablations (600 vs. 4800 samples)
- Input strategy comparison (fixed-size vs. chunking for long documents)
- Frozen vs. partial fine-tuning trade-off analysis
- Reproducible experiments via serialized datasets (`.pt`) and vocabulary (`vocab.pkl`)

**Tools & Frameworks**
- PyTorch — custom model training, dataset/dataloader pipeline
- Hugging Face Transformers — PhoBERT tokenizer and model
- Gensim — Doc2Vec training
- scikit-learn — evaluation metrics (accuracy, F1, precision, recall, classification report)
- pandas, NumPy — data processing
- Google Colab (GPU) — training environment
- matplotlib, seaborn — training curve visualization

---

## Setup & Usage

### Prerequisites
```bash
pip install torch transformers gensim underthesea scikit-learn pandas numpy matplotlib seaborn tqdm
```

### Quick Start

**Load and inspect the dataset:**
```python
import pandas as pd

df = pd.read_csv('ban_an.csv', encoding='utf-8-sig')
print(f"Shape: {df.shape}")          # (4800, 2)
print(df['Lĩnh vực'].value_counts()) # Label distribution
```

**Run the best model (PhoBERT Partial Fine-tuning):**
```bash
# Open in Jupyter or upload to Google Colab
jupyter notebook PhoBERT_Fine_tune/Partial_Finetune_PhoBERT.ipynb
```

**Recommended notebook order for learning:**
1. `Scratch_LSTM/Scratch_model_fixed_size.ipynb` — understand the full pipeline
2. `Scratch_LSTM/Scratch_model_chunking.ipynb` — see long-document strategies
3. `Doc2Vec_LSTM/Doc2Vec_LSTM_600.ipynb` — fast iteration with semantic embeddings
4. `Doc2Vec_LSTM/Doc2Vec_LSTM_4800.ipynb` — full-scale Doc2Vec experiment
5. `PhoBERT_Fine_tune/Freeze_All_PhoBERT.ipynb` — BERT as fixed feature extractor
6. `PhoBERT_Fine_tune/Partial_Finetune_PhoBERT.ipynb` — best performance

### Notes
- All notebooks mount **Google Drive** for dataset access; update the path to your Drive directory
- GPU (T4 or A100) is strongly recommended for PhoBERT notebooks
- Pre-tokenized datasets (`train_dataset.pt`, `test_dataset.pt`) and `vocab.pkl` are generated by the Scratch LSTM notebooks and reused downstream

---

## Acknowledgements

- **[PhoBERT](https://github.com/VinAIResearch/PhoBERT)** — VinAI Research for the Vietnamese BERT model
- **[Underthesea](https://github.com/undertheseanlp/underthesea)** — Vietnamese NLP toolkit
- **[Hugging Face Transformers](https://github.com/huggingface/transformers)** — model hub and training utilities
- **Dataset** — Vietnamese legal court verdict corpus