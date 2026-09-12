"""
TIJERE Joint Model — Phase B, Complete Architecture

Source: TIJERE (Mouiche & Saad, 2025), Section 3.4

Architecture (8 layers from the paper):
  1. Tokenization + MSLR generation
  2. SecureBERT+ Embedding
  3. BiGRU Layer
  4. Entity Type Embedding Layer
  5. NER Classification (Dense + CRF)
  6. Entity Pooling and Representation (for RE)
  7. Relation Classification (RE Dense + Softmax)
  8. Joint Loss (α·Loss_NER + β·Loss_RE)

This file implements layers 2-7 as a single nn.Module.
Layer 1 (MSLR) is handled by the dataset/data loader.
Layer 8 (loss) is computed in the forward method.
"""

import sys
import os
import torch
import torch.nn as nn
from torchcrf import CRF
from transformers import AutoModel

# Add project root to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    NUM_NER_LABELS,
    NUM_RELATIONS,
    NUM_ENTITY_TYPE_IDS,
)


class TIJEREModel(nn.Module):
    """
    TIJERE: Joint Entity and Relation Extraction Model

    Combines:
    - SecureBERT+ encoder (cybersecurity-specialized transformer)
    - BiGRU (bidirectional GRU for sequential dependencies)
    - NER head (Dense + CRF for BIO sequence labeling)
    - RE head (Entity Pooling + Entity Type Embedding + Dense + Softmax)

    Joint training with combined loss: L = α·L_NER + β·L_RE
    """

    def __init__(
        self,
        encoder_model_name: str = "ehsanaghaei/SecureBERT_Plus",
        encoder_hidden_size: int = 768,
        bigru_hidden_size: int = 256,
        bigru_num_layers: int = 1,
        bigru_dropout: float = 0.3,
        entity_type_embedding_dim: int = 512,
        num_ner_labels: int = NUM_NER_LABELS,
        num_entity_type_ids: int = NUM_ENTITY_TYPE_IDS,
        num_relations: int = NUM_RELATIONS,
        ner_loss_weight: float = 1.0,
        re_loss_weight: float = 1.0,
    ):
        super().__init__()

        self.ner_loss_weight = ner_loss_weight
        self.re_loss_weight = re_loss_weight
        self.bigru_output_dim = bigru_hidden_size * 2  # Bidirectional

        # ─── Layer 2: SecureBERT+ Encoder ───────────────────────
        # Produces contextual embeddings H^{SecureBERT+} ∈ ℝ^{T×768}
        try:
            self.encoder = AutoModel.from_pretrained(encoder_model_name)
            print(f"  [Model] Loaded encoder: {encoder_model_name}")
        except (OSError, RuntimeError, Exception) as e:
            fallback = "bert-base-uncased"
            print(f"  [Model] WARNING: Could not load '{encoder_model_name}': {type(e).__name__}")
            print(f"  [Model] Falling back to '{fallback}' for demo/testing purposes.")
            print(f"  [Model] For production, download SecureBERT+ manually or improve network.")
            self.encoder = AutoModel.from_pretrained(fallback)
            encoder_hidden_size = 768  # bert-base-uncased also has 768
        self.encoder_dropout = nn.Dropout(0.1)

        # ─── Layer 3: BiGRU ─────────────────────────────────────
        # Captures bidirectional sequential dependencies
        # Input: ℝ^{T×768} → Output: ℝ^{T×512}
        self.bigru = nn.GRU(
            input_size=encoder_hidden_size,
            hidden_size=bigru_hidden_size,
            num_layers=bigru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=bigru_dropout if bigru_num_layers > 1 else 0.0,
        )
        self.bigru_dropout = nn.Dropout(bigru_dropout)

        # ─── Layer 4: Entity Type Embedding ─────────────────────
        # Static embedding of entity type IDs
        # Maps entity type ID → dense vector matching BiGRU output dim
        self.entity_type_embedding = nn.Embedding(
            num_embeddings=num_entity_type_ids,
            embedding_dim=entity_type_embedding_dim,
        )

        # ─── Layer 5: NER Classification (Dense + CRF) ─────────
        # Projects BiGRU output to NER label space, then CRF decoding
        self.ner_dense = nn.Linear(self.bigru_output_dim, num_ner_labels)
        self.crf = CRF(num_ner_labels, batch_first=True)

        # ─── Layer 6 & 7: RE Classification ─────────────────────
        # Entity pooling (via entity_mask) + type embedding → Dense + Softmax
        # Input: [pool_E1; pool_E2; embed_type_E1; embed_type_E2]
        # Dim:   [512;     512;     512;            512] = 2048
        re_input_dim = (self.bigru_output_dim * 2) + (entity_type_embedding_dim * 2)
        self.re_dense = nn.Sequential(
            nn.Linear(re_input_dim, self.bigru_output_dim),
            nn.ReLU(),
            nn.Dropout(bigru_dropout),
            nn.Linear(self.bigru_output_dim, num_relations),
        )

        # RE loss function
        self.re_loss_fn = nn.CrossEntropyLoss()

    def _encode(self, input_ids, attention_mask):
        """
        SecureBERT+ encoding + BiGRU.

        Returns:
            H^{BiGRU} ∈ ℝ^{batch×T×(2·hidden)}
        """
        # SecureBERT+ forward
        encoder_output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        h_securebert = self.encoder_dropout(encoder_output.last_hidden_state)

        # BiGRU forward
        h_bigru, _ = self.bigru(h_securebert)
        h_bigru = self.bigru_dropout(h_bigru)

        return h_bigru

    def _ner_forward(self, h_bigru, attention_mask, ner_labels=None):
        """
        NER branch: Dense + CRF.

        Args:
            h_bigru: BiGRU output ∈ ℝ^{batch×T×dim}
            attention_mask: ∈ {0,1}^{batch×T}
            ner_labels: Gold BIO label IDs (for training)

        Returns:
            ner_loss: CRF negative log-likelihood (if labels provided)
            ner_predictions: List of predicted label ID sequences
        """
        # Project to NER label space
        emissions = self.ner_dense(h_bigru)  # (batch, T, num_ner_labels)

        # CRF mask (bool)
        crf_mask = attention_mask.bool()

        # Compute loss if labels are provided
        ner_loss = None
        if ner_labels is not None:
            # CRF expects labels within valid range
            ner_loss = -self.crf(emissions, ner_labels, mask=crf_mask, reduction="mean")

        # Decode best tag sequence
        ner_predictions = self.crf.decode(emissions, mask=crf_mask)

        return ner_loss, ner_predictions

    def _entity_pooling(self, h_bigru, entity_mask):
        """
        Pool entity representations using entity mask.

        Implements TIJERE Section 3.4.6:
        For each entity, compute mean of its token-level BiGRU representations.

        Args:
            h_bigru: ∈ ℝ^{batch×T×dim}
            entity_mask: ∈ {0,1}^{batch×T} — marks tokens of ONE entity

        Returns:
            Pooled entity representation ∈ ℝ^{batch×dim}
        """
        # Expand mask for broadcasting
        mask_expanded = entity_mask.unsqueeze(-1).float()  # (batch, T, 1)

        # Masked sum
        masked_sum = (h_bigru * mask_expanded).sum(dim=1)  # (batch, dim)

        # Count non-zero positions for mean
        mask_count = mask_expanded.sum(dim=1).clamp(min=1e-8)  # (batch, 1)

        # Mean pooling
        pooled = masked_sum / mask_count  # (batch, dim)

        return pooled

    def _re_forward(
        self,
        h_bigru,
        entity_mask_e1,
        entity_mask_e2,
        entity_type_e1,
        entity_type_e2,
        relation_labels=None,
    ):
        """
        RE branch: Entity Pooling + Type Embedding + Dense + Softmax.

        Args:
            h_bigru: ∈ ℝ^{batch×T×dim}
            entity_mask_e1: ∈ {0,1}^{batch×T} — mask for entity 1
            entity_mask_e2: ∈ {0,1}^{batch×T} — mask for entity 2
            entity_type_e1: ∈ ℤ^{batch} — type ID for entity 1
            entity_type_e2: ∈ ℤ^{batch} — type ID for entity 2
            relation_labels: ∈ ℤ^{batch} — gold relation labels (for training)

        Returns:
            re_loss: Cross-entropy loss (if labels provided)
            re_logits: Relation logits ∈ ℝ^{batch×num_relations}
        """
        # Entity pooling (TIJERE Section 3.4.6)
        pool_e1 = self._entity_pooling(h_bigru, entity_mask_e1)  # (batch, dim)
        pool_e2 = self._entity_pooling(h_bigru, entity_mask_e2)  # (batch, dim)

        # Entity type embedding (TIJERE Section 3.4.4)
        embed_type_e1 = self.entity_type_embedding(entity_type_e1)  # (batch, embed_dim)
        embed_type_e2 = self.entity_type_embedding(entity_type_e2)  # (batch, embed_dim)

        # Concatenate: [pool_E1; pool_E2; embed_type_E1; embed_type_E2]
        e_concat = torch.cat([pool_e1, pool_e2, embed_type_e1, embed_type_e2], dim=-1)

        # RE Dense → logits
        re_logits = self.re_dense(e_concat)  # (batch, num_relations)

        # Compute loss
        re_loss = None
        if relation_labels is not None:
            re_loss = self.re_loss_fn(re_logits, relation_labels)

        return re_loss, re_logits

    def forward(
        self,
        input_ids,
        attention_mask,
        ner_labels=None,
        entity_mask_e1=None,
        entity_mask_e2=None,
        entity_type_e1=None,
        entity_type_e2=None,
        relation_labels=None,
    ):
        """
        Full forward pass: joint NER + RE.

        Training mode:
            Returns combined loss + predictions.

        Inference mode (NER only, no entity pair info):
            Returns NER predictions only.

        Inference mode (NER + RE, with entity pairs):
            Returns both NER and RE predictions.

        Returns:
            Dict with keys:
              loss: total joint loss (training only)
              ner_loss: NER CRF loss
              re_loss: RE cross-entropy loss
              ner_predictions: List of predicted BIO label ID sequences
              re_logits: Relation logits (if entity pairs provided)
              re_predictions: Predicted relation IDs (if entity pairs provided)
        """
        # Shared encoder: SecureBERT+ → BiGRU
        h_bigru = self._encode(input_ids, attention_mask)

        # NER branch
        ner_loss, ner_predictions = self._ner_forward(
            h_bigru, attention_mask, ner_labels
        )

        result = {
            "ner_loss": ner_loss,
            "ner_predictions": ner_predictions,
        }

        # RE branch (only if entity pair info is provided)
        has_re = (
            entity_mask_e1 is not None
            and entity_mask_e2 is not None
            and entity_type_e1 is not None
            and entity_type_e2 is not None
        )

        if has_re:
            re_loss, re_logits = self._re_forward(
                h_bigru,
                entity_mask_e1,
                entity_mask_e2,
                entity_type_e1,
                entity_type_e2,
                relation_labels,
            )
            result["re_loss"] = re_loss
            result["re_logits"] = re_logits
            result["re_predictions"] = re_logits.argmax(dim=-1)

        # Combined loss (TIJERE Eq. 10: L = α·L_NER + β·L_RE)
        total_loss = None
        if ner_loss is not None:
            total_loss = self.ner_loss_weight * ner_loss
        if has_re and re_loss is not None:
            if total_loss is not None:
                total_loss = total_loss + self.re_loss_weight * re_loss
            else:
                total_loss = self.re_loss_weight * re_loss

        result["loss"] = total_loss

        return result
