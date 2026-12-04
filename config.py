"""
TIJERE Configuration
====================
Central configuration for the TIJERE (Threat Intelligence Joint Entity and
Relation Extraction) architecture.

Reference: https://github.com/imouiche/TIJERE
"""

import os
import torch

# =============================================================================
# Paths
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")

DATASET_FILE = os.path.join(DATA_DIR, "dnrti-je.json")
TRAIN_FILE = os.path.join(DATA_DIR, "train.json")
DEV_FILE = os.path.join(DATA_DIR, "dev.json")
TEST_FILE = os.path.join(DATA_DIR, "test.json")

# =============================================================================
# Model Selection
# =============================================================================
# Options: "roberta-base", "ehsanaghaei/SecureBERT", "ehsanaghaei/SecureBERT_Plus"
PLM_MODEL_NAME = "ehsanaghaei/SecureBERT_Plus"

# =============================================================================
# NER Labels — 13 entity types × BIO + O + null = 26 + 1 padding
# =============================================================================
NEID2TYPE = {
    0: "null",       # padding / null class
    1: "O",
    2: "B-Area",
    3: "I-Area",
    4: "B-Exp",
    5: "I-Exp",
    6: "B-Features",
    7: "I-Features",
    8: "B-HackOrg",
    9: "I-HackOrg",
    10: "B-OffAct",
    11: "I-OffAct",
    12: "B-Org",
    13: "I-Org",
    14: "B-Purp",
    15: "I-Purp",
    16: "B-SamFile",
    17: "I-SamFile",
    18: "B-SecTeam",
    19: "I-SecTeam",
    20: "B-Time",
    21: "I-Time",
    22: "B-Tool",
    23: "I-Tool",
    24: "B-Way",
    25: "I-Way",
}

NETYPE2ID = {v: k for k, v in NEID2TYPE.items()}
NUM_NER_LABELS = len(NEID2TYPE)  # 26

# =============================================================================
# RE Labels — 15 relation types + noRelation + null = 17
# =============================================================================
REID2TYPE = {
    0: "null",
    1: "noRelation",
    2: "targets",
    3: "uses",
    4: "locatedAt",
    5: "hasAttackTime",
    6: "hasCharacteristics",
    7: "associatedWith",
    8: "discovers",
    9: "monitors",
    10: "motivates",
    11: "analyses",
    12: "targetedBy",
    13: "usedBy",
    14: "discoveredBy",
    15: "monitoredBy",
    16: "motivatedBy",
}

RETYPE2ID = {v: k for k, v in REID2TYPE.items()}
NUM_RE_LABELS = len(REID2TYPE)  # 17

# =============================================================================
# Tokenizer / Sequence
# =============================================================================
MAX_SEQ_LEN = 150
DO_LOWER_CASE = True

# =============================================================================
# Model Hyperparameters (TIJERE architecture)
# =============================================================================
PLM_HIDDEN_SIZE = 768       # RoBERTa-base hidden size
BIGRU_HIDDEN_SIZE = 256     # BiGRU hidden dim (each direction)
BIGRU_NUM_LAYERS = 1
BIGRU_DROPOUT = 0.3

ENTITY_TYPE_EMB_DIM = 50    # Expert Domain Feature: entity-type embedding dim
RE_HIDDEN_DIM = 256         # RE classifier hidden dim
RE_DROPOUT = 0.3

# =============================================================================
# Training Hyperparameters
# =============================================================================
SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0

NER_LOSS_WEIGHT = 1.0       # CRF NER loss weight
RE_LOSS_WEIGHT = 1.0        # RE classification loss weight

# =============================================================================
# Focal Loss (RE head — handles class imbalance)
# =============================================================================
FOCAL_LOSS_GAMMA = 2.0      # Focusing parameter (0 = standard CE)
FOCAL_LOSS_ALPHA = None     # Per-class weight (None = uniform)

# =============================================================================
# Differential Learning Rates
# =============================================================================
PLM_LR = 2e-5               # PLM (pretrained) — slow fine-tuning
GRU_LR = 5e-4               # BiGRU — medium
HEAD_LR = 1e-3              # NER/RE task heads — fast learning

# =============================================================================
# Device
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# Data Split
# =============================================================================
TEST_SIZE = 0.2
VAL_TEST_SPLIT = 0.5
