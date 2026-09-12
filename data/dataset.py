"""
TIJERE Dataset with MSLR Generation

Source: TIJERE (Mouiche & Saad, 2025), Section 3.3 and 3.4.1

Implements:
- DNRTI-JE dataset loading (JSON format from TIJERE GitHub)
- Multisequence Labeling Representation (MSLR) generation
- Expert Domain Features (EDF): entity_mask + entity_type construction
- Entity pair enumeration for RE training/inference
- SecureBERT+ tokenization with BIO label alignment

A single sentence with K entity pairs produces K MSLR copies,
each with its own entity_mask, entity_type_ids, and relation_label.
"""

import json
import os
import sys
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    ENTITY_TYPES,
    ENTITY_TYPE_TO_ID,
    LABEL_TO_ID,
    RELATION_TO_ID,
    NUM_NER_LABELS,
)


class TIJEREDataset(Dataset):
    """
    Dataset for TIJERE joint NER+RE training.

    Each __getitem__ returns one MSLR sequence (one entity pair from one sentence).
    A single sentence with K entity pairs contributes K samples to the dataset.

    MSLR Structure per sample:
    - input_ids: SecureBERT+ token IDs
    - attention_mask: 1 for real tokens, 0 for padding
    - ner_labels: BIO label IDs (same across all MSLR copies of a sentence)
    - entity_mask_e1: binary mask for entity 1 tokens
    - entity_mask_e2: binary mask for entity 2 tokens
    - entity_type_e1: type ID for entity 1
    - entity_type_e2: type ID for entity 2
    - relation_label: relation type ID for this entity pair
    """

    def __init__(
        self,
        data_path: str,
        tokenizer_name: str = "ehsanaghaei/SecureBERT_Plus",
        max_seq_length: int = 256,
        is_inference: bool = False,
    ):
        self.max_seq_length = max_seq_length
        self.is_inference = is_inference
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except (OSError, RuntimeError, Exception):
            fallback = "bert-base-uncased"
            print(f"[Dataset] WARNING: Could not load tokenizer '{tokenizer_name}', using '{fallback}'")
            self.tokenizer = AutoTokenizer.from_pretrained(fallback)

        # Load and process data
        self.raw_data = self._load_data(data_path)
        self.mslr_samples = self._generate_mslr()

    def _load_data(self, data_path: str) -> List[Dict]:
        """Load DNRTI-JE format JSON data."""
        if not os.path.exists(data_path):
            print(f"[Dataset] Warning: {data_path} not found. Using empty dataset.")
            return []

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            # Handle nested format
            data = data.get("data", data.get("samples", [data]))
        if not isinstance(data, list):
            data = [data]

        return data

    def _align_bio_labels(
        self,
        text: str,
        entities: List[Dict],
        encoding,
    ) -> List[int]:
        """
        Align character-level entity annotations to token-level BIO labels.

        Args:
            text: Original text string.
            entities: List of entity dicts with start, end, type keys.
            encoding: Tokenizer output with offset_mapping.

        Returns:
            List of BIO label IDs aligned with tokenization.
        """
        offset_mapping = encoding.get("offset_mapping", [])
        bio_label_ids = [LABEL_TO_ID["O"]] * len(encoding["input_ids"])

        if not offset_mapping:
            return bio_label_ids

        # Sort entities by start position
        sorted_entities = sorted(entities, key=lambda e: e.get("start", 0))

        for entity in sorted_entities:
            ent_start = entity.get("start", -1)
            ent_end = entity.get("end", -1)
            ent_type = entity.get("type", "")

            if ent_start < 0 or ent_end <= ent_start or ent_type not in ENTITY_TYPES:
                continue

            b_label_id = LABEL_TO_ID.get(f"B-{ent_type}", 0)
            i_label_id = LABEL_TO_ID.get(f"I-{ent_type}", 0)

            is_first_token = True
            for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):
                if tok_start == 0 and tok_end == 0:
                    continue  # Skip special tokens
                if tok_start >= ent_start and tok_end <= ent_end:
                    bio_label_ids[tok_idx] = b_label_id if is_first_token else i_label_id
                    is_first_token = False
                elif tok_start >= ent_end:
                    break

        return bio_label_ids

    def _build_entity_mask(
        self,
        entity: Dict,
        offset_mapping: List[Tuple[int, int]],
        seq_length: int,
    ) -> List[int]:
        """
        Build binary entity mask for one entity.

        mask[i] = 1 if token i is part of this entity, 0 otherwise.
        """
        mask = [0] * seq_length
        ent_start = entity.get("start", -1)
        ent_end = entity.get("end", -1)

        if ent_start < 0 or ent_end <= ent_start:
            return mask

        for tok_idx, (tok_start, tok_end) in enumerate(offset_mapping):
            if tok_start == 0 and tok_end == 0:
                continue
            if tok_start >= ent_start and tok_end <= ent_end:
                mask[tok_idx] = 1
            elif tok_start >= ent_end:
                break

        return mask

    def _generate_mslr(self) -> List[Dict]:
        """
        Generate Multisequence Labeling Representation.

        For each sentence with K entity pairs:
        - Tokenize the sentence once
        - Generate K MSLR copies, one per entity pair
        - Each copy gets: same input_ids, same NER labels,
          but different entity_mask_e1, entity_mask_e2,
          entity_type_e1, entity_type_e2, relation_label

        Returns:
            List of MSLR sample dicts ready for __getitem__.
        """
        mslr_samples = []

        for sample in self.raw_data:
            text = sample.get("text", "")
            entities = sample.get("entities", [])
            relations = sample.get("relations", [])

            if not text:
                continue

            # Tokenize with offset mapping
            encoding = self.tokenizer(
                text,
                max_length=self.max_seq_length,
                padding="max_length",
                truncation=True,
                return_offsets_mapping=True,
                return_tensors=None,
            )

            input_ids = encoding["input_ids"]
            attention_mask = encoding["attention_mask"]
            offset_mapping = encoding["offset_mapping"]
            seq_length = len(input_ids)

            # Align BIO labels
            ner_label_ids = self._align_bio_labels(text, entities, encoding)

            # Build relation lookup: (head_idx, tail_idx) → relation_type
            relation_lookup = {}
            for rel in relations:
                head_idx = rel.get("head", -1)
                tail_idx = rel.get("tail", -1)
                rel_type = rel.get("type", "noRelation")
                if head_idx >= 0 and tail_idx >= 0:
                    relation_lookup[(head_idx, tail_idx)] = rel_type

            # Enumerate all entity pairs and generate MSLR copies
            num_entities = len(entities)
            if num_entities < 2:
                # Still create a sample for NER-only training (no RE pairs)
                mslr_samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "ner_label_ids": ner_label_ids,
                    "entity_mask_e1": [0] * seq_length,
                    "entity_mask_e2": [0] * seq_length,
                    "entity_type_e1": 0,
                    "entity_type_e2": 0,
                    "relation_label": RELATION_TO_ID["noRelation"],
                    "has_re": False,
                })
                continue

            # Generate one MSLR copy per entity pair
            for i in range(num_entities):
                for j in range(num_entities):
                    if i == j:
                        continue

                    ent_i = entities[i]
                    ent_j = entities[j]

                    # Entity masks (EDF — TIJERE Section 3.2)
                    mask_e1 = self._build_entity_mask(ent_i, offset_mapping, seq_length)
                    mask_e2 = self._build_entity_mask(ent_j, offset_mapping, seq_length)

                    # Entity type IDs (EDF — TIJERE Section 3.2)
                    type_e1 = ENTITY_TYPE_TO_ID.get(ent_i.get("type", "O"), 0)
                    type_e2 = ENTITY_TYPE_TO_ID.get(ent_j.get("type", "O"), 0)

                    # Relation label for this pair
                    rel_type = relation_lookup.get((i, j), "noRelation")
                    rel_label = RELATION_TO_ID.get(rel_type, 0)

                    mslr_samples.append({
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "ner_label_ids": ner_label_ids,
                        "entity_mask_e1": mask_e1,
                        "entity_mask_e2": mask_e2,
                        "entity_type_e1": type_e1,
                        "entity_type_e2": type_e2,
                        "relation_label": rel_label,
                        "has_re": True,
                    })

        return mslr_samples

    def __len__(self) -> int:
        return len(self.mslr_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.mslr_samples[idx]

        return {
            "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(sample["attention_mask"], dtype=torch.long),
            "ner_labels": torch.tensor(sample["ner_label_ids"], dtype=torch.long),
            "entity_mask_e1": torch.tensor(sample["entity_mask_e1"], dtype=torch.long),
            "entity_mask_e2": torch.tensor(sample["entity_mask_e2"], dtype=torch.long),
            "entity_type_e1": torch.tensor(sample["entity_type_e1"], dtype=torch.long),
            "entity_type_e2": torch.tensor(sample["entity_type_e2"], dtype=torch.long),
            "relation_label": torch.tensor(sample["relation_label"], dtype=torch.long),
            "has_re": torch.tensor(sample["has_re"], dtype=torch.bool),
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Custom collate function to batch MSLR samples."""
    result = {}
    for key in batch[0].keys():
        if key == "has_re":
            result[key] = torch.stack([b[key] for b in batch])
        else:
            result[key] = torch.stack([b[key] for b in batch])
    return result
