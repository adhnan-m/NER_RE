"""
TIJERE Inference
================
Load a trained TIJERE model and run joint NER + RE prediction on raw text.
"""

import torch
from typing import List, Dict, Tuple, Any

from config import (
    DEVICE, MAX_SEQ_LEN,
    NEID2TYPE, NETYPE2ID, REID2TYPE,
    PLM_MODEL_NAME, CHECKPOINT_DIR,
)
from data_utils import (
    RoBERTaEncoder,
    preprocess_text,
    tokenize_and_align_labels,
    generate_mapped_entities,
)
from model import TIJERE

import os


def load_model(checkpoint_path: str = None, device=DEVICE) -> TIJERE:
    """Load a trained TIJERE model from checkpoint."""
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    model = TIJERE()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict(
    model: TIJERE,
    text: str,
    encoder: RoBERTaEncoder = None,
    device=DEVICE,
) -> Dict[str, Any]:
    """
    Run TIJERE joint NER + RE on a single sentence.

    Returns:
        {
            "text": original text,
            "entities": [(start_word, end_word, text, type), ...],
            "relations": [(rel_type, entity_i_idx, entity_j_idx), ...],
        }
    """
    if encoder is None:
        encoder = RoBERTaEncoder()

    # Tokenise
    processed = preprocess_text(text)
    tokens, token_ids, word_ids_raw = encoder.tokenize(processed)

    # Build dummy labels (all O) just for tokenisation alignment
    words = text.split()
    dummy_labels = ["O"] * len(words)
    tokens_aligned, aligned_ids, token_ids_aligned = tokenize_and_align_labels(
        encoder, text, dummy_labels, NETYPE2ID
    )

    # Prepare input tensors
    seq_len = len(token_ids_aligned)
    pad_len = MAX_SEQ_LEN - seq_len

    input_ids = torch.tensor(
        token_ids_aligned + [0] * pad_len, dtype=torch.long
    ).unsqueeze(0).to(device)
    attention_mask = torch.tensor(
        [1] * seq_len + [0] * pad_len, dtype=torch.long
    ).unsqueeze(0).to(device)

    # ── Step 1: NER prediction ──
    plm_out = model.plm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    gru_out, _ = model.bigru(plm_out)
    ner_emissions = model.ner_projection(gru_out)
    ner_decoded = model.crf.decode(ner_emissions, mask=attention_mask.bool())[0]

    # Map decoded NER ids to tags
    ner_tags = [NEID2TYPE.get(t, "O") for t in ner_decoded]
    entities = generate_mapped_entities(tokens_aligned, ner_tags)

    # ── Step 2: RE prediction for each entity pair ──
    relations = []
    for i in range(len(entities)):
        for j in range(i + 1, len(entities)):
            # Build entity-pair mask
            mask = [0] * seq_len
            for p in range(entities[i][0], entities[i][1]):
                if p < seq_len:
                    mask[p] = 1
            for p in range(entities[j][0], entities[j][1]):
                if p < seq_len:
                    mask[p] = 1

            entity_pair_mask = torch.tensor(
                mask + [0] * pad_len, dtype=torch.long
            ).unsqueeze(0).to(device)

            # Entity type ids
            etype_i = NETYPE2ID.get("B-" + entities[i][2], 0)
            etype_j = NETYPE2ID.get("B-" + entities[j][2], 0)
            entity_type_ids = torch.tensor(
                [[etype_i, etype_j]], dtype=torch.long
            ).to(device)

            # Forward RE branch (reuse gru_out)
            # [IMPROVED] Attention pooling instead of mean pooling
            attn_scores = model.entity_attention(gru_out).squeeze(-1)
            attn_scores = attn_scores.masked_fill(entity_pair_mask == 0, float("-inf"))
            attn_weights = torch.softmax(attn_scores, dim=1)
            attn_weights = attn_weights.nan_to_num(0.0)
            pooled = torch.bmm(attn_weights.unsqueeze(1), gru_out).squeeze(1)
            etype_emb_0 = model.entity_type_embedding(entity_type_ids[:, 0])
            etype_emb_1 = model.entity_type_embedding(entity_type_ids[:, 1])
            re_input = torch.cat([pooled, etype_emb_0, etype_emb_1], dim=-1)
            re_logits = model.re_classifier(re_input)
            re_pred = re_logits.argmax(dim=-1).item()

            rel_name = REID2TYPE.get(re_pred, "noRelation")
            if rel_name != "noRelation":
                relations.append((rel_name, i, j))

    # Build entity text spans
    entity_results = []
    for start, end, etype in entities:
        # Reconstruct entity text from tokens (remove Ġ prefix)
        span_tokens = tokens_aligned[start:end]
        entity_text = "".join(t.replace("Ġ", " ") for t in span_tokens).strip()
        entity_results.append({
            "text": entity_text,
            "type": etype,
            "start_token": start,
            "end_token": end,
        })

    relation_results = []
    for rel_type, eidx_i, eidx_j in relations:
        relation_results.append({
            "relation": rel_type,
            "head": entity_results[eidx_i]["text"],
            "head_type": entity_results[eidx_i]["type"],
            "tail": entity_results[eidx_j]["text"],
            "tail_type": entity_results[eidx_j]["type"],
        })

    return {
        "text": text,
        "entities": entity_results,
        "relations": relation_results,
    }
