"""
BIO Label Converter — Phase A, Bridge Module

Converts Phase A's JSON entity output format to BIO token-level labels
compatible with the CRF-based NER training in Phase B.

This is the bridge between the two phases:
- Phase A outputs: [{entity: "APT29", type: "HackOrg", start: 0, end: 5}, ...]
- Phase B expects: BIO token labels aligned with SecureBERT+ tokenization

Input:  (text, entity_spans, entity_types) from Phase A
Output: Token-level BIO label sequences aligned with SecureBERT+ tokenization
"""

import sys
import os
from typing import Dict, List, Optional, Tuple

from transformers import AutoTokenizer


class BIOLabelConverter:
    """
    Converts character-level entity annotations to token-level BIO labels.

    Handles the critical alignment between:
    - Character offsets (from Phase A's JSON output)
    - Subword token positions (from SecureBERT+ tokenizer)
    """

    def __init__(self, tokenizer_name: str = "ehsanaghaei/SecureBERT_Plus"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def convert_to_bio(
        self,
        text: str,
        entities: List[Dict],
        max_length: int = 256,
    ) -> Dict:
        """
        Convert a (text, entities) sample to tokenized BIO labels.

        Args:
            text: The CTI text string.
            entities: List of entity dicts with keys:
                      entity (str), type (str), start (int), end (int)
            max_length: Max sequence length for tokenizer.

        Returns:
            Dict with:
              input_ids: List[int]  — tokenized input
              attention_mask: List[int]
              bio_labels: List[str] — BIO labels per token
              bio_label_ids: List[int] — numeric BIO label IDs
              entities: List[Dict] — original entities (for reference)
        """
        # Add parent path for config import
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from config import LABEL_TO_ID

        # Tokenize with offset mapping to align characters → tokens
        encoding = self.tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_offsets_mapping=True,
            return_tensors=None,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        offset_mapping = encoding["offset_mapping"]

        # Sort entities by start position
        sorted_entities = sorted(entities, key=lambda e: e.get("start", 0))

        # Initialize BIO labels — all "O"
        bio_labels = ["O"] * len(input_ids)

        # For each entity, find the corresponding tokens
        for entity in sorted_entities:
            entity_start = entity.get("start", -1)
            entity_end = entity.get("end", -1)
            entity_type = entity.get("type", "")

            if entity_start < 0 or entity_end < 0 or not entity_type:
                continue

            is_first_token = True
            for token_idx, (tok_start, tok_end) in enumerate(offset_mapping):
                # Skip special tokens ([CLS], [SEP], padding)
                if tok_start == 0 and tok_end == 0:
                    continue

                # Check if this token overlaps with the entity span
                if tok_start >= entity_start and tok_end <= entity_end:
                    if is_first_token:
                        bio_labels[token_idx] = f"B-{entity_type}"
                        is_first_token = False
                    else:
                        bio_labels[token_idx] = f"I-{entity_type}"
                elif tok_start >= entity_end:
                    break

        # Convert labels to IDs
        bio_label_ids = [LABEL_TO_ID.get(label, 0) for label in bio_labels]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "bio_labels": bio_labels,
            "bio_label_ids": bio_label_ids,
            "entities": entities,
            "text": text,
        }

    def convert_batch(
        self,
        samples: List[Dict],
        max_length: int = 256,
    ) -> List[Dict]:
        """
        Convert a batch of Phase A samples to BIO-labeled training data.

        Args:
            samples: List of dicts with "text" and "entities" keys
                    (output from HighConsistencyFilter)
            max_length: Max sequence length.

        Returns:
            List of converted samples with BIO labels.
        """
        results = []
        for sample in samples:
            text = sample["text"]
            entities = sample.get("entities", [])
            converted = self.convert_to_bio(text, entities, max_length)
            # Preserve SC score metadata
            converted["sample_sc_score"] = sample.get("sample_sc_score", 0)
            results.append(converted)
        return results
