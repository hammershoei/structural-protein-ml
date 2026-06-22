# Project 1: Sequence-to-Property Prediction using ESM-2

## Project Overview
This project evaluates whether a the pre-trained protein language model ESM-8M can predict global biophysical properties—specifically protein thermostability (melting point, $T_m$)—directly from raw amino acid sequences without structural inputs or multiple sequence alignments (MSAs). 

The architecture leverages a frozen ESM-2 transformer backbone paired with a custom downstream linear regression head trained on the Meltome Atlas dataset.

---

## Technical Stack
* **Core Deep Learning:** PyTorch
* **Transformer Backbone:** Hugging Face Transformers (`esm2_t6_8M_UR50D`)
* **Data Processing:** Pandas

---

## Pipeline Implementation

### 1. Modularity and Structure
The project code is separated into dedicated engineering scripts to maintain production standards:
* `dataset.py`: Implements a custom PyTorch `Dataset` that handles online tokenization and padding.
* `model.py`: Defines the neural network wrapper architecture, freezes the transformer base, and performs sequence representation pooling.
* `train.py`: Controls data pipeline ingestion, optimizer stepping, loss logging, and checkpointing.

### 2. Dataset Pipeline & Tokenization
The script ingests the homology-partitioned `mixed_split.csv` dataset. Sequences exceeding 1028 amino acids are dropped during preprocessing to maintain memory bounds. The dataset handles online tokenization using the ESM-2 tokenizer:
* Sequences are padded up to a strict `max_length=512` to make training faster in this project.
* Out-of-bounds sequences are cleanly truncated.
* Token outputs return both numerical `input_ids` and an `attention_mask` to prevent the model from processing padding characters.

### 3. Model Architecture
The network freezes all parameters of the 8-million parameter ESM-2 backbone, extracting raw sequence representations from `last_hidden_state`. 
* **Mean Pooling:** The sequence embeddings are multiplied by the attention mask to eliminate padding token noise, then averaged over the sequence dimension to yield a static $1 \times 320$ representation vector for the entire protein.
* **Regression Head:** A simple linear layer (`nn.Linear(320, 1)`) maps the final sequence representation directly to a single continuous temperature value ($T_m$).

---

