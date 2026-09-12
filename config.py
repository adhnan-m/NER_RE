"""
Unified Configuration for the Hybrid CTI Entity–Relation Extraction System.

Architecture:
  Phase A (Paper 1): LLM-based zero-shot self-improving NER for data generation
  Phase B (TIJERE):  Joint neural NER+RE with SecureBERT+ / BiGRU / MSLR / EDF / CRF

References:
  Paper 1: "A zero-shot self-improving NER method for CTI via knowledge injection"
           Jiang et al., Cybersecurity (Springer), 2025
  TIJERE:  "TIJERE: A Novel Threat Intelligence Joint Extraction Model"
           Mouiche & Saad, Knowledge-Based Systems, 2025
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ──────────────────────────────────────────────
# Entity Type Schema (DNRTI-JE, from TIJERE)
# ──────────────────────────────────────────────

ENTITY_TYPES: List[str] = [
    "HackOrg",    # Hacker organization / threat actor group
    "OffAct",     # Offensive action / attack activity
    "SamFile",    # Sample file / malware sample
    "SecTeam",    # Security team / researcher organization
    "Tool",       # Hacking tool / software
    "Time",       # Temporal reference
    "Purp",       # Purpose / motivation
    "Area",       # Geographic area / region
    "Org",        # Organization (victim / target)
    "Way",        # Attack method / technique
    "Exp",        # Exploit / vulnerability
    "Features",   # Characteristics / attributes
]

# BIO label set derived from entity types
BIO_LABELS: List[str] = ["O"]  # Outside
for etype in ENTITY_TYPES:
    BIO_LABELS.append(f"B-{etype}")
    BIO_LABELS.append(f"I-{etype}")

LABEL_TO_ID: Dict[str, int] = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID_TO_LABEL: Dict[int, str] = {idx: label for label, idx in LABEL_TO_ID.items()}

NUM_NER_LABELS: int = len(BIO_LABELS)
NUM_ENTITY_TYPES: int = len(ENTITY_TYPES)

# ──────────────────────────────────────────────
# Relation Types (DNRTI-JE Ontology, from TIJERE)
# ──────────────────────────────────────────────

RELATION_TYPES: List[str] = [
    "noRelation",
    "analyses",
    "associatedWith",
    "discovers",
    "discoveredBy",
    "hasAttackTime",
    "hasCharacteristics",
    "locatedAt",
    "monitors",
    "monitoredBy",
    "motivates",
    "motivatedBy",
    "uses",
    "usedBy",
    "targets",
    "targetedBy",
]

RELATION_TO_ID: Dict[str, int] = {rel: idx for idx, rel in enumerate(RELATION_TYPES)}
ID_TO_RELATION: Dict[int, str] = {idx: rel for rel, idx in RELATION_TO_ID.items()}
NUM_RELATIONS: int = len(RELATION_TYPES)

# Entity type to ID for entity type embedding
ENTITY_TYPE_TO_ID: Dict[str, int] = {"O": 0}  # 0 = no entity type
for idx, etype in enumerate(ENTITY_TYPES, start=1):
    ENTITY_TYPE_TO_ID[etype] = idx

ID_TO_ENTITY_TYPE: Dict[int, str] = {v: k for k, v in ENTITY_TYPE_TO_ID.items()}
NUM_ENTITY_TYPE_IDS: int = len(ENTITY_TYPE_TO_ID)  # 13 (O + 12 types)


# ──────────────────────────────────────────────
# Phase A Configuration (Paper 1: ZS-SI-CTINER)
# ──────────────────────────────────────────────

@dataclass
class PhaseAConfig:
    """Configuration for Paper 1's self-improving NER data generation."""

    # Local LLM settings (via Ollama)
    llm_model: str = "mistral"              # Ollama model name
    llm_base_url: str = "http://localhost:11434"

    # Self-consistency parameters (from Paper 1, Table 3)
    num_sampling_rounds: int = 10           # N: number of annotation rounds per sample
    temperature: float = 0.7                # T: LLM sampling temperature
    num_demo_samples: int = 16              # k: demonstrations in prompt
    num_nearest_neighbors: int = 50         # K_nn: candidates before MDIDR selection

    # Threshold filtering (from Paper 1, Section 3.3)
    entity_threshold: float = 0.5           # θ_entity: min entity-level SC score
    sample_threshold: float = 0.5           # θ_sample: min sample-level SC score

    # Knowledge base paths
    seed_examples_path: str = "phase_a/knowledge/seed_examples.json"
    knowledge_base_path: str = "phase_a/knowledge/kb.json"

    # Output
    output_dir: str = "data/pseudo_labeled"


# ──────────────────────────────────────────────
# Phase B Configuration (TIJERE: Joint NER+RE)
# ──────────────────────────────────────────────

@dataclass
class PhaseBConfig:
    """Configuration for TIJERE's joint neural extraction model."""

    # SecureBERT+ encoder
    encoder_model_name: str = "ehsanaghaei/SecureBERT_Plus"
    encoder_hidden_size: int = 768          # SecureBERT+ output dim
    max_seq_length: int = 256               # Max tokens per sequence

    # BiGRU
    bigru_hidden_size: int = 256            # Hidden dim per direction (total = 512)
    bigru_num_layers: int = 1
    bigru_dropout: float = 0.3

    # Entity Type Embedding
    entity_type_embedding_dim: int = 512    # Must match BiGRU output dim (2 * 256)

    # NER head
    ner_dense_hidden: int = 512             # Matches BiGRU output dim
    num_ner_labels: int = NUM_NER_LABELS

    # RE head
    re_dense_hidden: int = 512
    num_relations: int = NUM_RELATIONS

    # Training
    learning_rate: float = 2e-5
    encoder_learning_rate: float = 1e-5     # Lower LR for pretrained encoder
    batch_size: int = 8
    num_epochs: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Loss weights (α and β from TIJERE Eq. 10)
    ner_loss_weight: float = 1.0            # α
    re_loss_weight: float = 1.0             # β

    # Data
    train_data_path: str = "data/dnrti_je/train.json"
    val_data_path: str = "data/dnrti_je/val.json"
    test_data_path: str = "data/dnrti_je/test.json"

    # Model save
    model_save_dir: str = "checkpoints"
    best_model_path: str = "checkpoints/best_model.pt"


# ──────────────────────────────────────────────
# Project Paths
# ──────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Ensure key directories exist
DIRS_TO_CREATE = [
    os.path.join(PROJECT_ROOT, "data", "dnrti_je"),
    os.path.join(PROJECT_ROOT, "data", "pseudo_labeled"),
    os.path.join(PROJECT_ROOT, "phase_a", "knowledge"),
    os.path.join(PROJECT_ROOT, "checkpoints"),
    os.path.join(PROJECT_ROOT, "logs"),
]


def ensure_dirs():
    """Create project directories if they don't exist."""
    for d in DIRS_TO_CREATE:
        os.makedirs(d, exist_ok=True)
