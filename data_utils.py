"""
TIJERE Data Utilities
=====================
Dataset loading, preprocessing, tokenisation with RoBERTa / SecureBERT,
BIO-label alignment, and multi-sequence relation-pair generation.

Mirrors the data pipeline from:
  https://github.com/imouiche/TIJERE
"""

import json
import re
import os
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from sklearn.model_selection import train_test_split
from transformers import RobertaTokenizerFast

import torch
from torch.utils.data import Dataset, DataLoader

from config import (
    NEID2TYPE, NETYPE2ID, RETYPE2ID,
    MAX_SEQ_LEN, PLM_MODEL_NAME, SEED,
    TEST_SIZE, VAL_TEST_SPLIT,
    DATASET_FILE, TRAIN_FILE, DEV_FILE, TEST_FILE, DATA_DIR,
)


# ============================================================================
# Text Pre-processing  (handle abbreviations like U.S. → US)
# ============================================================================
_ABBREV_RE = re.compile(r'\b([A-Z])\.([A-Z])(?:\.([A-Z]))?\b\.')


def preprocess_text(text: str) -> str:
    """Collapse abbreviations (e.g. U.S. → US) so tokeniser keeps them as one token."""
    return _ABBREV_RE.sub(lambda m: ''.join(m.groups('')), text)


# ============================================================================
# Tokeniser wrapper (RoBERTa / SecureBERT)
# ============================================================================
class RoBERTaEncoder:
    """Thin wrapper around RobertaTokenizerFast with word-id alignment helpers."""

    def __init__(self, model_name: str = PLM_MODEL_NAME):
        self.tokenizer = RobertaTokenizerFast.from_pretrained(
            model_name, add_prefix_space=True
        )

    def tokenize(self, text: str):
        enc = self.tokenizer(
            text, return_offsets_mapping=True, is_split_into_words=False
        )
        tokens = enc.tokens()
        token_ids = enc["input_ids"]
        word_ids = enc.word_ids()
        return tokens, token_ids, word_ids


# ============================================================================
# Word-id post-processing (fix sub-word merging for RoBERTa)
# ============================================================================
def _fix_word_ids(word_ids: list, idx: int) -> list:
    for k in range(idx, len(word_ids)):
        if word_ids[k] is not None:
            word_ids[k] -= 1
    return word_ids


def _postprocess_word_ids(tokens: list, word_ids: list) -> list:
    """
    RoBERTa uses Ġ-prefix to denote word-initial tokens. Tokens without
    this prefix that get a *new* word-id should inherit the previous id
    (they're sub-words, not new words).
    """
    for idx in range(1, len(tokens)):
        tok = tokens[idx]
        if (
            not tok.startswith("Ġ")
            and word_ids[idx] is not None
            and tok != "."
            and word_ids[idx] != word_ids[idx - 1]
        ):
            word_ids[idx] = word_ids[idx - 1]
            word_ids = _fix_word_ids(word_ids, idx + 1)
    return word_ids


# ============================================================================
# BIO-label alignment
# ============================================================================
def tokenize_and_align_labels(
    encoder: RoBERTaEncoder,
    text: str,
    entity_labels: List[str],
    label2id: Dict[str, int],
) -> Tuple[List[str], List[int], List[int]]:
    """
    Tokenise *text* with the PLM tokeniser and align the word-level
    BIO *entity_labels* to sub-word tokens.

    Returns:
        tokens   – list of sub-word strings (incl. <s>, </s>)
        aligned  – integer label per token
        ids      – token-id integers
    """
    processed = preprocess_text(text)
    tokens, token_ids, word_ids = encoder.tokenize(processed)
    word_ids = _postprocess_word_ids(tokens, word_ids)

    aligned: List[int] = []
    prev_wid = None
    for wid in word_ids:
        if wid is None:
            aligned.append(label2id["O"])
        elif wid == prev_wid:
            aligned.append(aligned[-1])  # sub-word inherits
        else:
            lbl = entity_labels[wid] if 0 <= wid < len(entity_labels) else "O"
            aligned.append(label2id.get(lbl, label2id["O"]))
        prev_wid = wid

    return tokens, aligned, token_ids


# ============================================================================
# Entity-span detection from aligned BIO tokens
# ============================================================================
def generate_mapped_entities(
    tokens: List[str], labels: List[str]
) -> List[Tuple[int, int, str]]:
    """
    Walk token–label pairs and return (start, end, entity_type) spans.
    Subword tokens that lack the Ġ prefix are merged into the current entity.
    """
    entities = []
    pairs = list(zip(tokens, labels))
    idx = 0
    while idx < len(pairs):
        _, lbl = pairs[idx]
        if lbl.startswith("B-"):
            start = idx
            etype = lbl[2:]
            while (
                idx + 1 < len(pairs)
                and (
                    pairs[idx + 1][1].startswith("I-")
                    or (not pairs[idx + 1][0].startswith("Ġ") and pairs[idx + 1][0] != ".")
                )
            ):
                idx += 1
            entities.append((start, idx + 1, etype))
        idx += 1
    return entities


# ============================================================================
# Build multi-sequence RE samples (MSLR scheme)
# ============================================================================
def _pad(arr: list, length: int, value: int = 0) -> list:
    if len(arr) > length:
        return arr[:length]
    return arr + [value] * (length - len(arr))


def build_samples(
    data: List[Dict[str, Any]],
    encoder: RoBERTaEncoder,
    max_len: int = MAX_SEQ_LEN,
) -> Dict[str, np.ndarray]:
    """
    Convert raw JSON entries into tensors following the TIJERE MSLR scheme.

    For every entity-pair (i, j) in a sentence we produce one training sample
    with:
      • input_ids          – PLM token ids (padded)
      • attention_mask     – 1 where real tokens exist
      • entity_pair_mask   – 1 at positions belonging to entity-i or entity-j
      • entity_type_ids    – [type_id_of_entity_i, type_id_of_entity_j]
      • ner_labels         – BIO label ids per token (shared across pairs)
      • re_label           – relation class id for this pair
    """
    all_input_ids = []
    all_attention = []
    all_entity_masks = []
    all_entity_type_ids = []
    all_ner_labels = []
    all_re_labels = []

    for item in data:
        text = item["text"]
        entities = item["entities"]
        relations = item["relations"]
        ent_labels = item["ent_labels"]

        tokens, aligned, token_ids = tokenize_and_align_labels(
            encoder, text, ent_labels, NETYPE2ID
        )
        labels_str = [NEID2TYPE[lid] for lid in aligned]
        mapped = generate_mapped_entities(tokens, labels_str)

        # relation lookup: (entity_i_idx, entity_j_idx) → relation_type
        rel_map = {
            (src, tgt): rtype for rtype, tgt, src in relations
        }

        # BIO tags for NER (with null padding for <s>…</s>)
        bio = ["null"] + [NEID2TYPE[l] for l in aligned[1:-1]] + ["null"]
        # Ensure it doesn't go beyond aligned length
        if len(bio) > len(aligned):
            bio = bio[: len(aligned)]
        elif len(bio) < len(aligned):
            bio = bio + ["null"] * (len(aligned) - len(bio))
        ner_ids = [NETYPE2ID.get(b, 0) for b in bio]

        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                # Entity-pair mask
                mask = [0] * len(tokens)
                if i < len(mapped):
                    for p in range(mapped[i][0], mapped[i][1]):
                        mask[p] = 1
                if j < len(mapped):
                    for p in range(mapped[j][0], mapped[j][1]):
                        mask[p] = 1

                # Entity type ids (B-prefix)
                etype_i = NETYPE2ID.get("B-" + entities[i][3], 0)
                etype_j = NETYPE2ID.get("B-" + entities[j][3], 0)

                # Relation label
                rtype = rel_map.get((i, j), "noRelation")
                re_id = RETYPE2ID.get(rtype, RETYPE2ID["noRelation"])

                all_input_ids.append(_pad(list(token_ids), max_len))
                all_attention.append(_pad([1] * len(tokens), max_len))
                all_entity_masks.append(_pad(mask, max_len))
                all_entity_type_ids.append([etype_i, etype_j])
                all_ner_labels.append(_pad(list(ner_ids), max_len))
                all_re_labels.append(re_id)

    return {
        "input_ids": np.array(all_input_ids, dtype=np.int64),
        "attention_mask": np.array(all_attention, dtype=np.int64),
        "entity_pair_mask": np.array(all_entity_masks, dtype=np.int64),
        "entity_type_ids": np.array(all_entity_type_ids, dtype=np.int64),
        "ner_labels": np.array(all_ner_labels, dtype=np.int64),
        "re_labels": np.array(all_re_labels, dtype=np.int64),
    }


# ============================================================================
# PyTorch Dataset
# ============================================================================
class TIJEREDataset(Dataset):
    """Wraps pre-built numpy arrays into a PyTorch map-style dataset."""

    def __init__(self, arrays: Dict[str, np.ndarray]):
        self.data = {k: torch.from_numpy(v) for k, v in arrays.items()}
        self.length = len(next(iter(self.data.values())))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}


# ============================================================================
# High-level data loading helpers
# ============================================================================
def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: List[Dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def prepare_splits(dataset_path: str = DATASET_FILE):
    """
    Load the full DNRTI-JE dataset and create train / dev / test JSON files.
    80 / 10 / 10 split (same as the original TIJERE code).
    """
    data = load_json(dataset_path)
    train, temp = train_test_split(data, test_size=TEST_SIZE, random_state=SEED)
    dev, test = train_test_split(temp, test_size=VAL_TEST_SPLIT, random_state=SEED)

    save_json(train, TRAIN_FILE)
    save_json(dev, DEV_FILE)
    save_json(test, TEST_FILE)

    print(f"Train: {len(train)} | Dev: {len(dev)} | Test: {len(test)}")
    return train, dev, test


def get_dataloaders(
    batch_size: int,
    encoder: Optional[RoBERTaEncoder] = None,
    max_len: int = MAX_SEQ_LEN,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build DataLoaders from saved split files.
    If split files don't exist, generate them from the full dataset.
    """
    if encoder is None:
        encoder = RoBERTaEncoder()

    if not all(os.path.exists(p) for p in [TRAIN_FILE, DEV_FILE, TEST_FILE]):
        prepare_splits()

    train_data = load_json(TRAIN_FILE)
    dev_data = load_json(DEV_FILE)
    test_data = load_json(TEST_FILE)

    print("Building training samples …")
    train_arrays = build_samples(train_data, encoder, max_len)
    print("Building dev samples …")
    dev_arrays = build_samples(dev_data, encoder, max_len)
    print("Building test samples …")
    test_arrays = build_samples(test_data, encoder, max_len)

    train_loader = DataLoader(
        TIJEREDataset(train_arrays), batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    dev_loader = DataLoader(
        TIJEREDataset(dev_arrays), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        TIJEREDataset(test_arrays), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, dev_loader, test_loader
