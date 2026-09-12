# Hybrid CTI Entity-Relation Extraction System

A **B.Tech Cyber Threat Intelligence** project that extracts entity-relation triples from Cyber Threat Intelligence (CTI) text using a hybrid two-phase architecture combining two research papers.

## Example

**Input:**
```
APT29 used Mimikatz to compromise XYZ Bank in the United States.
```

**Output:**
```
Entities:
  [HackOrg] APT29
  [Tool]    Mimikatz
  [Org]     XYZ Bank
  [Area]    United States

Triples:
  (APT29, uses, Mimikatz)
  (APT29, targets, XYZ Bank)
  (XYZ Bank, locatedAt, United States)
```

---

## Architecture

The system integrates two papers into a sequential **two-phase pipeline**:

| Phase | Paper | Role |
|-------|-------|------|
| **Phase A** (Offline) | *"A zero-shot self-improving NER method for CTI via knowledge injection"* — Jiang et al., 2025 | LLM-based data generator: produces high-quality pseudo-labeled NER annotations on unlabeled CTI text |
| **Phase B** (Training + Inference) | *"TIJERE: A Novel Threat Intelligence Joint Extraction Model"* — Mouiche & Saad, 2025 | Supervised neural joint NER+RE model: SecureBERT+ -> BiGRU -> CRF (NER) + Entity Pooling/Type Embedding -> Dense (RE) |

### Data Flow

```
                          Phase A (Offline)                          Phase B (Neural)
                    ┌─────────────────────────┐              ┌──────────────────────────┐
 Unlabeled CTI  --> │ Domain Knowledge Extractor│              │    SecureBERT+ Encoder    │
    Text            │ Reliable Data Annotator   │ Pseudo-      │         BiGRU             │
                    │ High-Consistency Filter   │ Labeled  --> │   ┌─────────┬──────────┐  │
                    │ Self-Retrieval Reasoner   │ Data (BIO)   │   │ NER Head │  RE Head │  │
                    └─────────────────────────┘              │   │(Dense+CRF)│(Pool+Dense)│ │
                                                              │   └─────────┴──────────┘  │
 DNRTI-JE Gold Data ─────────────────────────────────────────>│                            │
                                                              └──────────────────────────┘
                                                                         │
                                                                         v
                                                              Entity-Relation Triples
                                                              (APT29, uses, Mimikatz)
```

---

## Project Structure

```
NER_RE/
├── config.py                           # Entity types, relation types, hyperparameters
├── main.py                             # CLI entry point
├── requirements.txt                    # Python dependencies
│
├── phase_a/                            # Paper 1: Self-Improving NER (LLM-based)
│   ├── domain_knowledge_extractor.py   #   LLM knowledge generation per entity type
│   ├── reliable_data_annotator.py      #   Multi-round LLM annotation (Co-STAR prompts)
│   ├── high_consistency_filter.py      #   SC scoring + two-stage threshold filtering
│   ├── self_retrieval_reasoner.py      #   Demo pool + MDIDR retrieval
│   ├── bio_label_converter.py          #   JSON entities -> BIO token labels (bridge)
│   └── pipeline.py                     #   Orchestrates the full self-improving loop
│
├── models/                             # TIJERE: Joint Neural Model
│   └── tijere_model.py                 #   SecureBERT+ -> BiGRU -> CRF + RE Dense
│
├── data/                               # Dataset handling
│   └── dataset.py                      #   MSLR generation, BIO alignment, entity pairs
│
├── training/                           # Training pipeline
│   ├── trainer.py                      #   Joint NER+RE training loop
│   └── evaluate.py                     #   P/R/F1 metrics for NER and RE
│
├── inference/                          # Inference pipeline
│   └── predict.py                      #   Text -> entities -> pairs -> relations -> triples
│
├── checkpoints/                        # Saved model weights (created at runtime)
└── data/dnrti_je/                      # Training data directory (created at runtime)
```

---

## Setup on a New System

### Prerequisites

- **Python 3.10+** (tested on Python 3.13)
- **Git**
- **GPU (optional):** CUDA-compatible GPU recommended for faster training. CPU works but is slower (~10 min/epoch on demo data).
- **Ollama (optional):** Only needed for Phase A (LLM-based data generation). Not required for Phase B training/inference.

### Step 1: Clone the Repository

```bash
git clone https://github.com/<your-username>/NER_RE.git
cd NER_RE
```

### Step 2: Create a Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

**With GPU (CUDA):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers pytorch-crf sentence-transformers seqeval scikit-learn tqdm pyyaml ollama
```

**CPU only:**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers pytorch-crf sentence-transformers seqeval scikit-learn tqdm pyyaml ollama
```

Or install all at once from `requirements.txt`:
```bash
pip install -r requirements.txt
```

> **Note:** The first run will download the **SecureBERT+** model (~500 MB) from HuggingFace. This is a one-time download and will be cached for future runs.

### Step 4: Verify Installation

Run the built-in demo to verify everything works:

```bash
python main.py --demo
```

This will:
1. Create sample training data (6 CTI sentences)
2. Generate MSLR datasets
3. Download SecureBERT+ (first time only)
4. Train the TIJERE model for 2 epochs
5. Run inference on test sentences

Expected output: decreasing loss across epochs and triple-format output.

---

## Usage

### Quick Demo

```bash
python main.py --demo
```

### Train on Your Data

Prepare training data in DNRTI-JE JSON format:

```json
[
  {
    "text": "APT29 used Mimikatz to compromise XYZ Bank.",
    "entities": [
      {"start": 0, "end": 5, "type": "HackOrg", "text": "APT29"},
      {"start": 11, "end": 19, "type": "Tool", "text": "Mimikatz"},
      {"start": 34, "end": 42, "type": "Org", "text": "XYZ Bank"}
    ],
    "relations": [
      {"head": 0, "tail": 1, "type": "uses"},
      {"head": 0, "tail": 2, "type": "targets"}
    ]
  }
]
```

Then train:

```bash
python main.py --phase b --mode train \
  --train-data data/dnrti_je/train.json \
  --val-data data/dnrti_je/val.json \
  --epochs 4 \
  --batch-size 8
```

### Run Inference

```bash
python main.py --phase b --mode infer \
  --model-path checkpoints/best_model.pt \
  --text "Lazarus Group exploited CVE-2023-23397 to target financial institutions."
```

### Generate Pseudo-Labels with Phase A (Optional)

Requires [Ollama](https://ollama.com/) running locally:

```bash
# Install and start Ollama, then pull a model
ollama pull mistral

# Prepare a text file with one CTI sentence per line
# Then run Phase A
python main.py --phase a --input data/unlabeled_cti.txt
```

---

## Entity Types (DNRTI-JE Schema)

| Type | Description | Example |
|------|-------------|---------|
| HackOrg | Threat actor group | APT29, Lazarus Group |
| OffAct | Offensive action | phishing campaign |
| SamFile | Malware sample | payload.exe |
| SecTeam | Security team | FireEye, CrowdStrike |
| Tool | Hacking tool | Mimikatz, Cobalt Strike |
| Time | Temporal reference | January 2023 |
| Purp | Purpose/motivation | espionage |
| Area | Geographic region | United States |
| Org | Target organization | XYZ Bank |
| Way | Attack method | spear-phishing |
| Exp | Exploit/vulnerability | CVE-2021-44228 |
| Features | Malware characteristics | encrypted communication |

## Relation Types

| Relation | Example |
|----------|---------|
| uses | (APT29, uses, Mimikatz) |
| targets | (APT29, targets, XYZ Bank) |
| locatedAt | (XYZ Bank, locatedAt, United States) |
| discovers | (FireEye, discovers, Fancy Bear) |
| analyses | (Kaspersky, analyses, trojan sample) |
| hasAttackTime | (APT29, hasAttackTime, 2023) |
| hasCharacteristics | (malware, hasCharacteristics, persistence) |
| motivates | (espionage, motivates, APT29) |
| monitors | (CrowdStrike, monitors, DarkSide) |
| associatedWith | (tool, associatedWith, campaign) |

---

## Configuration

All hyperparameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `encoder_model_name` | `ehsanaghaei/SecureBERT_Plus` | Pretrained transformer encoder |
| `max_seq_length` | 256 | Maximum token sequence length |
| `bigru_hidden_size` | 256 | BiGRU hidden dim (total = 512 bidirectional) |
| `learning_rate` | 2e-5 | Learning rate for task-specific layers |
| `encoder_learning_rate` | 1e-5 | Lower LR for pretrained encoder |
| `batch_size` | 8 | Training batch size |
| `num_epochs` | 4 | Number of training epochs |
| `ner_loss_weight` | 1.0 | Weight for NER loss (alpha) |
| `re_loss_weight` | 1.0 | Weight for RE loss (beta) |

---

## References

1. Jiang, Y., et al. (2025). *"A zero-shot self-improving NER method for cyber threat intelligence via knowledge injection."* Cybersecurity (Springer).

2. Mouiche, I. & Saad, S. (2025). *"TIJERE: A Novel Threat Intelligence Joint Extraction Model based on Analyst Expert Knowledge."* Knowledge-Based Systems.

---

## License

This project is for academic/research purposes as part of a B.Tech Cyber Threat Intelligence project.
