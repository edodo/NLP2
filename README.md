# 🌐 Neural Machine Translation: English to French
An advanced Natural Language Processing (NLP) pipeline designed to translate English sentences into French. This repository showcases and compares two distinct architectural approaches for machine translation: a custom **Sequence-to-Sequence (Seq2Seq) LSTM model with Attention**, and a state-of-the-art **Pre-trained Transformer (MarianMT)**.

This repository contains the complete implementation, deployment tracking, and empirical evaluation developed as a core course project for **INFO6153: Natural Language Processing 2** at **Fanshawe College**.

---

## 🚀 Key Features
* **Full NLP Pipeline Execution:** Covers dataset loading, comprehensive cleaning/normalization, vocabulary tokenization, padding, modeling, training, and multi-angle evaluation.
* **Dual Architecture Benchmarking:** Deep analysis comparing custom recurrent networks (`LSTM + Attention`) against attention-only transformer blocks (`MarianMT`).
* **Advanced Evaluation Metrics:** Implements corpus-level **BLEU-4 Score** using the Chencherry smoothing method alongside deep qualitative error reflections.
* **Accelerated Backend Infrastructure:** Optimized utilizing TensorFlow and PyTorch mixed-precision frameworks over an NVIDIA CUDA-accelerated WSL2 environment.

---
## 📁 Repository Structure

```text

├── Project_English_to_French_Translation.ipynb   # Main interactive Jupyter Notebook

├── README.md                                     # Project documentation (This file)

└── .gitignore                                    # Standard git exclusionary rules
```



## 🛠️ Environment & Prerequisites

The codebase is built and fully validated inside a dedicated Linux/WSL2 Anaconda environment.


### Core Dependencies
OS Platform: Ubuntu via WSL2 (Windows Subsystem for Linux)

Language Runtime: Python 3.11+

Deep Learning Frameworks: TensorFlow 2.21.0+, PyTorch 2.x+

Hardware Acceleration: NVIDIA CUDA 12.8 compatible (e.g., RTX 5060 Laptop GPU)

Key NLP Libraries: transformers, datasets, nltk, sacremoses, sentencepiece

### Local Environment Installation
```
# Create and activate the specialized NLP environment
conda create -n nlp python=3.11 -y
conda activate nlp

# Install Deep Learning core framework packages
pip install tensorflow torch torchvision torchaudio

# Install Hugging Face ecosystems and text utilities
pip install transformers datasets sentencepiece sacremoses nltk

# Install auxiliary data science tools
pip install pandas numpy scikit-learn seaborn matplotlib tqdm
```

## 🔄 NLP Data Pipeline & Preprocessing

### 1. Data Ingestion
Parallel translation sentence pairs are streamed directly from the Hugging Face hub using the OPUS Books (en-fr) dataset (Helsinki-NLP/opus_books), containing 127,085 raw translation pairs.

### 2. Cleaning & Normalization
To reduce computational bottlenecks and clean background noise, the following text constraints were applied:

- Case folding to lower-case elements.
- Exclusion of special characters while strictly preserving accented French graphemes (àâçéèêëîïôûùüÿñæœ).
- Dynamic truncation filter limiting phrases to a maximum of 30 words.
- Injection of <START> and <END> boundary tokens into the French target configurations.

Resulting Preprocessed Dataset Size: 100,365 highly clean sequence rows.

### 3. Data Splits
The cleared dataset is split into reproducible, isolated portions using scikit-learn (random_state=42):
- Training Set (80%): 80,292 rows
- Validation Set (10%): 10,036 rows
- Test Set (10%): 10,037 rows

## 🏗️ Model Architectures

Architecture A: Custom Seq2Seq with Attention (TensorFlow)
- Encoder: Embedding layer (Dimension: 192) followed by a recurrent LSTM block (Hidden units: 192) that captures temporal forward dependencies.
- Decoder: Embedded target tracking injected with initial states from the encoder, coupled with a standard Bahdanau-style Attention layer to prevent fixed-length context compression bottlenecks.
- Loss Function: SparseCategoricalCrossentropy combined with Teacher Forcing during the training process.
- Regularization: Built-in EarlyStopping tracks validation loss validation limits (patience=3) to mitigate overfitting.

Architecture B: Pre-trained MarianMT Transformer (PyTorch)
- Model Endpoint: Helsinki-NLP/opus-mt-en-fr
- Underlying Design: A specialized Transformer-based encoder-decoder translation framework pre-trained on the massive multi-domain open-source OPUS parallel corpus. Evaluated via zero-shot inference to leverage massive context-aware matrix weights.

## 📊 Evaluation & Empirical Comparison

Both translation models were evaluated quantitatively on a randomized subset of the unseen Test Set using the Corpus BLEU-4 metric (with Chencherry Smoothing Method 1).

| Translation Model Framework | Evaluated Test Subset Size | Measured BLEU-4 Score |
|---|---|---|
|Custom Attention-based Seq2Seq|200 Samples|0.0853|
|Pre-trained MarianMT Transformer|200 Samples|0.1783|


## 🔍 Core Reflections & Key Insights  
**The Transformer Advantage:**    
The Pre-trained Transformer out-performed the custom Seq2Seq model by a large margin (BLEU-4: 0.1783 vs 0.0853).  
This highlights how multi-head self-attention mechanisms eliminate the temporal bottlenecks of recurrent loops, allowing the system to preserve long-range dependencies far better than traditional LSTMs.

**Seq2Seq Limitations:**  
While the custom Seq2Seq model successfully resolved basic short expressions (e.g., “she kissed me” -> “elle m'embrassa”),  
it showed substantial structural decay when translating sentences longer than 15 words.  
This limitation can cause repetitive word looping and semantic hallucination due to gradual context dilution.

**BLEU Metric Constraints:**  
The BLEU score acts as a conservative lower bound because it depends strictly on literal n-gram matching.  
It often penalizes grammatically elegant translations simply for using alternative valid synonyms (e.g., using "espoir" instead of the reference text's "espérance").

## 🎓 Academic Disclaimer

This repository is an official submission for the course INFO6153 Natural Language Processing 2 project assignment at Fanshawe College (Due: August 2026).  

Code patterns or architecture analyses are presented here solely for academic demonstration and personal portfolio reference.

