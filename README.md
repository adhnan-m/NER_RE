# 🚀 TIJERE: Threat Intelligence Joint Entity & Relation Extraction

A modular PyTorch implementation of the **TIJERE** architecture for joint Named Entity Recognition (NER) and Relation Extraction (RE) on Cyber Threat Intelligence (CTI) text.

> **Reference:** [imouiche/TIJERE](https://github.com/imouiche/TIJERE)

---

## 🧠 Architecture

```
Input Text
    ↓
Tokenisation (RoBERTa / SecureBERT⁺)  +  BIO Label Alignment
    ↓
PLM Encoder (contextual embeddings)
    ↓
BiGRU (sequential modelling)
    ├───→ Linear → CRF                    ← NER Head (valid BIO transitions)
    └───→ Entity-Pair Pooling              ← RE Head
            + Entity Type Embeddings           (Expert Domain Features)
            → Dense → Softmax
```

### Key Innovations (from the paper)
- **Multi-Sequence Labeling Representation (MSLR):** generates a separate training sequence per entity pair, enabling overlapping relation capture
- **Expert Domain Features (EDF):** entity masks (positional focus) + entity type embeddings (semantic grounding)
- **CRF for NER:** enforces valid BIO transition constraints
- **Security-Aware PLM:** supports SecureBERT⁺ for reduced domain ambiguity

---

## 📁 Project Structure

```
NER_RE/
├── config.py          # Central configuration (labels, hyperparams, paths)
├── data_utils.py      # Tokenisation, BIO alignment, MSLR sample generation
├── model.py           # TIJERE model (PLM → BiGRU → CRF + RE classifier)
├── trainer.py         # Training loop with joint loss
├── evaluate.py        # Test-set evaluation with detailed reports
├── inference.py       # Single-sentence prediction
├── main.py            # CLI entry point
├── requirements.txt   # Python dependencies
├── data/              # Dataset JSON files (gitignored)
│   └── dnrti-je.json  # DNRTI-JE dataset (download separately)
├── checkpoints/       # Saved model weights (gitignored)
└── logs/              # Training history (gitignored)
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place the dataset
Download `dnrti-je.json` from the [TIJERE repo](https://github.com/imouiche/TIJERE) and place it in `data/`:
```
data/dnrti-je.json
```

### 3. Prepare data splits
```bash
python main.py prepare
```

### 4. Train
```bash
python main.py train
```

### 5. Evaluate
```bash
python main.py evaluate
```

### 6. Predict
```bash
python main.py predict "APT33 used NANOCORE to target Saudi Arabian organizations in 2018"
```

---

## 📊 Dataset: DNRTI-JE

| Property        | Value                          |
|-----------------|--------------------------------|
| Entity types    | 13 (Area, Exp, Features, HackOrg, OffAct, Org, Purp, SamFile, SecTeam, Time, Tool, Way) |
| Relation types  | 15 + noRelation                |
| Labelling       | BIO scheme                     |
| Total samples   | ~6,579 sentences               |

---

## ⚙️ Configuration

All hyperparameters are centralised in [`config.py`](config.py):

| Parameter          | Default          |
|--------------------|------------------|
| PLM                | `roberta-base`   |
| Max sequence length| 150              |
| BiGRU hidden       | 256              |
| Entity type emb    | 50               |
| Batch size         | 16               |
| Epochs             | 30               |
| Learning rate      | 2e-5             |

To use **SecureBERT⁺**, change `PLM_MODEL_NAME` in `config.py`:
```python
PLM_MODEL_NAME = "ehsanaghaei/SecureBERT_Plus"
```

---

## 📌 License

This implementation follows the original TIJERE repository. See the original repo for licensing details.
