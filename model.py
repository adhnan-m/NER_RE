"""
TIJERE Model — Joint NER + RE
==============================
Exact architecture from the TIJERE paper:

  Input
    ↓
  PLM (RoBERTa / SecureBERT⁺)  ──  contextual token embeddings
    ↓
  BiGRU                         ──  sequential modelling
    ├──→  CRF                   ──  NER head (valid BIO transitions)
    └──→  Entity Pooling        ──  RE head
            + Entity Type Emb       (Expert Domain Features)
            + Dense Classifier

Reference: https://github.com/imouiche/TIJERE
"""

import torch
import torch.nn as nn
from transformers import RobertaModel
from torchcrf import CRF

# ── Compatibility patch for older PyTorch (<2.0) ─────────────────────
# Newer `transformers` passes weights_only=True to torch.load(), which
# is not supported by PyTorch < 2.0.  We strip that kwarg if it fails.
import inspect as _inspect
_orig_torch_load = torch.load
if "weights_only" not in _inspect.signature(_orig_torch_load).parameters:
    def _patched_torch_load(*args, **kwargs):
        kwargs.pop("weights_only", None)
        return _orig_torch_load(*args, **kwargs)
    torch.load = _patched_torch_load
# ─────────────────────────────────────────────────────────────────────

from config import (
    PLM_MODEL_NAME,
    PLM_HIDDEN_SIZE,
    NUM_NER_LABELS,
    NUM_RE_LABELS,
    BIGRU_HIDDEN_SIZE,
    BIGRU_NUM_LAYERS,
    BIGRU_DROPOUT,
    ENTITY_TYPE_EMB_DIM,
    RE_HIDDEN_DIM,
    RE_DROPOUT,
)


class TIJERE(nn.Module):
    """
    Joint NER + RE model following the TIJERE architecture.

    NER path:  PLM → BiGRU → Linear → CRF
    RE  path:  PLM → BiGRU → entity-pair pooling ⊕ entity-type embeddings → MLP → softmax
    """

    def __init__(
        self,
        plm_name: str = PLM_MODEL_NAME,
        plm_hidden: int = PLM_HIDDEN_SIZE,
        num_ner_labels: int = NUM_NER_LABELS,
        num_re_labels: int = NUM_RE_LABELS,
        gru_hidden: int = BIGRU_HIDDEN_SIZE,
        gru_layers: int = BIGRU_NUM_LAYERS,
        gru_dropout: float = BIGRU_DROPOUT,
        etype_emb_dim: int = ENTITY_TYPE_EMB_DIM,
        re_hidden: int = RE_HIDDEN_DIM,
        re_dropout: float = RE_DROPOUT,
        freeze_plm: bool = False,
    ):
        super().__init__()

        # ── PLM encoder ──────────────────────────────────────────────
        self.plm = RobertaModel.from_pretrained(plm_name)
        if freeze_plm:
            for p in self.plm.parameters():
                p.requires_grad = False

        # ── BiGRU (shared backbone after PLM) ────────────────────────
        self.bigru = nn.GRU(
            input_size=plm_hidden,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )
        bigru_out = gru_hidden * 2  # bidirectional

        # ── NER head: Linear → CRF ──────────────────────────────────
        self.ner_projection = nn.Linear(bigru_out, num_ner_labels)
        self.crf = CRF(num_ner_labels, batch_first=True)

        # ── RE head ──────────────────────────────────────────────────
        # Expert Domain Features: entity-type embedding
        self.entity_type_embedding = nn.Embedding(
            num_ner_labels, etype_emb_dim, padding_idx=0
        )

        # RE classifier input = concat of:
        #   entity-pair pooled repr (bigru_out)
        #   + entity_type_emb × 2 (for both entities)
        re_input_dim = bigru_out + etype_emb_dim * 2

        self.re_classifier = nn.Sequential(
            nn.Linear(re_input_dim, re_hidden),
            nn.ReLU(),
            nn.Dropout(re_dropout),
            nn.Linear(re_hidden, num_re_labels),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,        # (B, L)
        attention_mask: torch.Tensor,    # (B, L)
        entity_pair_mask: torch.Tensor,  # (B, L)  — 1 at entity positions
        entity_type_ids: torch.Tensor,   # (B, 2)  — type ids of entity pair
        ner_labels: torch.Tensor = None, # (B, L)  — for CRF loss
        re_labels: torch.Tensor = None,  # (B,)    — for CE loss
    ):
        # 1) PLM contextual embeddings
        plm_out = self.plm(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state  # (B, L, H)

        # 2) BiGRU sequential modelling
        gru_out, _ = self.bigru(plm_out)  # (B, L, 2*gru_hidden)

        # ── NER branch ───────────────────────────────────────────────
        ner_emissions = self.ner_projection(gru_out)  # (B, L, num_ner)

        # ── RE branch ───────────────────────────────────────────────
        # Masked entity-pair pooling (mean of entity tokens)
        mask_f = entity_pair_mask.unsqueeze(-1).float()  # (B, L, 1)
        pooled = (gru_out * mask_f).sum(dim=1) / (mask_f.sum(dim=1) + 1e-9)  # (B, D)

        # Expert Domain Feature: entity-type embeddings
        etype_emb_0 = self.entity_type_embedding(entity_type_ids[:, 0])  # (B, E)
        etype_emb_1 = self.entity_type_embedding(entity_type_ids[:, 1])  # (B, E)

        re_input = torch.cat([pooled, etype_emb_0, etype_emb_1], dim=-1)
        re_logits = self.re_classifier(re_input)  # (B, num_re)

        # ── Loss computation ─────────────────────────────────────────
        loss = None
        ner_loss = None
        re_loss = None

        if ner_labels is not None:
            # CRF loss (negative log-likelihood)
            ner_loss = -self.crf(
                ner_emissions, ner_labels, mask=attention_mask.bool(), reduction="mean"
            )

        if re_labels is not None:
            re_loss = nn.functional.cross_entropy(re_logits, re_labels)

        if ner_loss is not None and re_loss is not None:
            loss = ner_loss + re_loss

        return {
            "loss": loss,
            "ner_loss": ner_loss,
            "re_loss": re_loss,
            "ner_emissions": ner_emissions,
            "re_logits": re_logits,
        }

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    def decode_ner(
        self, ner_emissions: torch.Tensor, attention_mask: torch.Tensor
    ) -> list:
        """Viterbi decode using the CRF layer."""
        return self.crf.decode(ner_emissions, mask=attention_mask.bool())

    def predict_re(self, re_logits: torch.Tensor) -> torch.Tensor:
        """Argmax over relation logits."""
        return re_logits.argmax(dim=-1)
