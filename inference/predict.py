"""
Inference Pipeline — Text → Entities → Pairs → Relations → Triples

Implements the TIJERE inference-time data flow:
  1. New CTI text → SecureBERT+ tokenizer → input_ids
  2. SecureBERT+ → BiGRU → H^{BiGRU}
  3. NER Dense + CRF → BIO labels → decoded entities
  4. Enumerate all entity pairs → C(n,2) pairs
  5. For each pair: construct entity_mask, entity_type_ids
  6. Entity Pooling + Type Embedding → RE Dense + Softmax → relation
  7. Filter "noRelation" → output (E1, relation, E2) triples

This is the final output stage. Implementation stops at triples.
"""

import sys
import os
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    ENTITY_TYPES,
    ENTITY_TYPE_TO_ID,
    ID_TO_LABEL,
    ID_TO_RELATION,
    LABEL_TO_ID,
)
from models.tijere_model import TIJEREModel


class InferencePipeline:
    """
    Full inference pipeline: cleaned CTI text → entity–relation triples.

    This is the Phase B inference-time component. Paper 1's contribution
    is already baked into the model through training data. At inference,
    only the TIJERE neural model runs (single forward pass per entity pair).
    """

    def __init__(
        self,
        model: TIJEREModel,
        tokenizer_name: str = "ehsanaghaei/SecureBERT_Plus",
        max_seq_length: int = 256,
        device: Optional[str] = None,
    ):
        self.model = model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except (OSError, RuntimeError, Exception):
            fallback = "bert-base-uncased"
            print(f"[Inference] WARNING: Could not load tokenizer '{tokenizer_name}', using '{fallback}'")
            self.tokenizer = AutoTokenizer.from_pretrained(fallback)
        self.max_seq_length = max_seq_length

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def _decode_bio_to_entities(
        self,
        tokens: List[str],
        bio_labels: List[str],
        offset_mapping: List[Tuple[int, int]],
        original_text: str,
    ) -> List[Dict]:
        """
        Decode BIO label sequence to entity spans.

        Consecutive B-type, I-type tokens form one entity.
        Entity text is reconstructed from original text using character offsets.

        Returns:
            List of entity dicts: {text, type, start, end, token_start, token_end}
        """
        entities = []
        current_entity = None

        for idx, (label, (char_start, char_end)) in enumerate(zip(bio_labels, offset_mapping)):
            # Skip special tokens
            if char_start == 0 and char_end == 0:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                continue

            if label.startswith("B-"):
                # Close previous entity if any
                if current_entity:
                    entities.append(current_entity)

                entity_type = label[2:]
                current_entity = {
                    "type": entity_type,
                    "start": char_start,
                    "end": char_end,
                    "token_start": idx,
                    "token_end": idx + 1,
                }

            elif label.startswith("I-") and current_entity:
                entity_type = label[2:]
                if entity_type == current_entity["type"]:
                    # Extend current entity
                    current_entity["end"] = char_end
                    current_entity["token_end"] = idx + 1
                else:
                    # Type mismatch — close current and start new
                    entities.append(current_entity)
                    current_entity = {
                        "type": entity_type,
                        "start": char_start,
                        "end": char_end,
                        "token_start": idx,
                        "token_end": idx + 1,
                    }

            else:
                # "O" label or mismatched I- — close current entity
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None

        if current_entity:
            entities.append(current_entity)

        # Add text field from original text
        for entity in entities:
            entity["text"] = original_text[entity["start"]:entity["end"]]

        return entities

    @torch.no_grad()
    def extract_triples(self, text: str) -> Dict:
        """
        Full pipeline: text → entities → pairs → relations → triples.

        Args:
            text: Cleaned CTI text string.

        Returns:
            Dict with:
              text: original text
              entities: list of extracted entities
              triples: list of (subject, relation, object) tuples
              all_pairs: list of all entity pair relation predictions (including noRelation)
        """
        # Step 1: Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        offset_mapping = encoding["offset_mapping"][0].tolist()

        # Step 2-3: SecureBERT+ → BiGRU → NER → entities
        h_bigru = self.model._encode(input_ids, attention_mask)
        _, ner_predictions = self.model._ner_forward(h_bigru, attention_mask)

        # Decode BIO labels to entity spans
        pred_label_ids = ner_predictions[0]  # First (only) sample in batch
        pred_labels = [ID_TO_LABEL.get(lid, "O") for lid in pred_label_ids]

        # Get tokens for reference
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

        entities = self._decode_bio_to_entities(
            tokens, pred_labels, offset_mapping, text
        )

        # Step 4: Enumerate all entity pairs
        n = len(entities)
        if n < 2:
            return {
                "text": text,
                "entities": entities,
                "triples": [],
                "all_pairs": [],
            }

        triples = []
        all_pairs = []

        # Step 5-6: For each pair, construct MSLR inputs and predict relation
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                ent_i = entities[i]
                ent_j = entities[j]

                # Construct entity masks
                seq_length = input_ids.shape[1]
                mask_e1 = torch.zeros(1, seq_length, dtype=torch.long, device=self.device)
                mask_e2 = torch.zeros(1, seq_length, dtype=torch.long, device=self.device)

                for tok_idx in range(ent_i["token_start"], ent_i["token_end"]):
                    mask_e1[0, tok_idx] = 1
                for tok_idx in range(ent_j["token_start"], ent_j["token_end"]):
                    mask_e2[0, tok_idx] = 1

                # Entity type IDs
                type_e1 = torch.tensor(
                    [ENTITY_TYPE_TO_ID.get(ent_i["type"], 0)],
                    dtype=torch.long, device=self.device
                )
                type_e2 = torch.tensor(
                    [ENTITY_TYPE_TO_ID.get(ent_j["type"], 0)],
                    dtype=torch.long, device=self.device
                )

                # Step 6: RE prediction
                re_loss, re_logits = self.model._re_forward(
                    h_bigru, mask_e1, mask_e2, type_e1, type_e2
                )

                rel_probs = torch.softmax(re_logits, dim=-1)
                rel_id = re_logits.argmax(dim=-1).item()
                rel_name = ID_TO_RELATION.get(rel_id, "noRelation")
                rel_confidence = rel_probs[0, rel_id].item()

                pair_info = {
                    "subject": ent_i["text"],
                    "subject_type": ent_i["type"],
                    "object": ent_j["text"],
                    "object_type": ent_j["type"],
                    "relation": rel_name,
                    "confidence": rel_confidence,
                }
                all_pairs.append(pair_info)

                # Step 7: Filter noRelation
                if rel_name != "noRelation":
                    triples.append((ent_i["text"], rel_name, ent_j["text"]))

        return {
            "text": text,
            "entities": entities,
            "triples": triples,
            "all_pairs": all_pairs,
        }

    def extract_batch(self, texts: List[str]) -> List[Dict]:
        """Process multiple texts through the pipeline."""
        return [self.extract_triples(text) for text in texts]

    def format_triples(self, result: Dict) -> str:
        """Format extraction result as readable text."""
        lines = [f"Text: {result['text']}", ""]

        lines.append("Entities:")
        for ent in result["entities"]:
            lines.append(f"  [{ent['type']}] {ent['text']}")

        lines.append("")
        lines.append("Triples:")
        if result["triples"]:
            for subj, rel, obj in result["triples"]:
                lines.append(f"  ({subj}, {rel}, {obj})")
        else:
            lines.append("  No relations found.")

        return "\n".join(lines)
