# NLP Cyberbullying Detection: Bi-LSTM & Embedding Analysis

## Overview
This project engineers a multi-class Natural Language Processing (NLP) pipeline to categorize social media text into 6 distinct classes of cyberbullying. The core focus of this project is benchmarking sequence-modeling architectures (Simple RNN vs. Bidirectional LSTM) and conducting a comparative analysis of word embedding strategies to handle highly toxic, non-standard text data.

## Methodology & Pipeline
* **Data Engineering & Preprocessing:** Engineered a text-cleaning pipeline using `NLTK` to handle lemmatization, stopword removal, and noise reduction in messy social media text.
* **Programmatic Data Augmentation:** Utilized the `TextAttack` library to generate synthetic text data, successfully mitigating severe class imbalances within the dataset.
* **Architectural Benchmarking:** Implemented and compared two sequence models using TensorFlow/Keras:
  1. A baseline Simple RNN.
  2. A Bidirectional LSTM (Bi-LSTM) to capture deep contextual dependencies from both past and future states in the text sequence.

## Key Findings: Architectural Tradeoffs & Domain Mismatch
This project revealed two critical insights regarding model complexity and embedding strategies:

**1. Model Complexity vs. Performance (RNN vs. Bi-LSTM)**
* **From-Scratch Embeddings:** The Simple RNN slightly outperformed the Bi-LSTM (**89.7% vs. 88.4%**). Because cyberbullying tweets are typically short sequences, the heavier Bi-LSTM architecture was susceptible to slight overfitting. The Simple RNN proved that increased architectural complexity does not inherently guarantee better generalization on short-text multi-class problems.

**2. The "GloVe Anomaly" & Domain Mismatch**
* **The Problem:** Pre-trained GloVe embeddings severely degraded performance for both models (RNN dropped to **79.4%**, Bi-LSTM dropped to **83.2%**). GloVe is trained on formal text (Wikipedia), leading to massive Out-Of-Vocabulary (OOV) rates when applied to tweets heavily populated with toxic slang, emojis, and deliberate misspellings. 
* **Contextual Rescue:** Interestingly, while GloVe degraded both models, the Bi-LSTM outperformed the Simple RNN in this constrained scenario. The Bi-LSTM's bidirectional context allowed it to heavily rely on the surrounding recognized words to infer the semantic weight of the missing OOV slang, making it more resilient to the domain mismatch than the unidirectional RNN.

## Tech Stack
* **Framework:** TensorFlow / Keras
* **NLP Libraries:** NLTK, TextAttack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy

## Dataset & Reproducibility
The cyberbullying text dataset used for training and evaluation is included in this repository. The pipeline is entirely plug-and-play. To reproduce the results, simply clone the repository and execute the Jupyter Notebook sequentially.
