# Legal Document Classification

A machine learning project for classifying Vietnamese legal documents into different domains using various deep learning approaches.

## Overview

This project implements multiple neural network architectures to classify Vietnamese legal documents into categories such as "Kinh tế" (Economic), "Dân sự" (Civil), etc. The project explores different approaches including LSTM from scratch, Doc2Vec with LSTM, and PhoBERT fine-tuning.

## Dataset

- **File**: `ban_an.csv`
- **Structure**: 
  - `Nội dung vụ án`: Legal document content (Vietnamese text)
  - `Lĩnh vực`: Legal domain/category
- **Language**: Vietnamese
- **Format**: CSV with UTF-8 encoding

## Project Structure

```
Legal_document_classification/
├── README.md
├── ban_an.csv                          # Dataset
├── Doc2Vec_LSTM/                       # Doc2Vec + LSTM approach
│   ├── Doc2Vec_LSTM_4800.ipynb        # Full dataset version
│   └── Doc2Vec_LSTM_600.ipynb         # Subset version
├── PhoBERT_Fine_tune/                  # PhoBERT fine-tuning approach
│   ├── Freeze_All_PhoBERT.ipynb       # Frozen PhoBERT layers
│   └── Partial_Finetune_PhoBERT.ipynb # Partial fine-tuning
└── Scratch_LSTM/                       # LSTM from scratch
    ├── Scratch_model_chunking.ipynb    # Chunking approach
    └── Scratch_model_fixed_size.ipynb  # Fixed size approach
```

## Approaches

### 1. LSTM from Scratch
- **Location**: `Scratch_LSTM/`
- **Description**: Custom LSTM implementation for text classification
- **Variants**:
  - Fixed size input processing
  - Text chunking approach

### 2. Doc2Vec + LSTM
- **Location**: `Doc2Vec_LSTM/`
- **Description**: Combines Doc2Vec embeddings with LSTM networks
- **Variants**:
  - Full dataset (4800 samples)
  - Subset (600 samples)

### 3. PhoBERT Fine-tuning
- **Location**: `PhoBERT_Fine_tune/`
- **Description**: Fine-tuning Vietnamese BERT model (PhoBERT)
- **Variants**:
  - Frozen layers approach
  - Partial fine-tuning approach

## Requirements

```bash
# Core dependencies
pandas
numpy
tensorflow/keras
torch
transformers
gensim
scikit-learn
matplotlib
seaborn

# Vietnamese NLP
underthesea
vncorenlp
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Legal_document_classification
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Explore the dataset**
   ```python
   import pandas as pd
   df = pd.read_csv('ban_an.csv', encoding='utf-8-sig')
   print(df.head())
   print(df['Lĩnh vực'].value_counts())
   ```

4. **Run experiments**
   - Open any of the Jupyter notebooks
   - Follow the step-by-step implementation
   - Compare results across different approaches

## Model Performance

| Approach | Accuracy | Notes |
|----------|----------|-------|
| LSTM from Scratch | TBD | Custom implementation |
| Doc2Vec + LSTM | TBD | Document embeddings |
| PhoBERT Fine-tune | TBD | Pre-trained transformer |

## Key Features

- **Multi-approach comparison**: Evaluate different neural architectures
- **Vietnamese text processing**: Specialized handling for Vietnamese legal documents
- **Comprehensive evaluation**: Multiple metrics and visualization
- **Modular design**: Each approach in separate notebooks for easy comparison

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Vietnamese legal document dataset
- PhoBERT model by VinAI Research
- Underthesea Vietnamese NLP toolkit

## Contact

For questions or suggestions, please open an issue in the repository.