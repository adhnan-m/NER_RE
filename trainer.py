"""
TIJERE Training Loop
====================
Trains the joint NER + RE model with:
  • AdamW optimiser with linear warmup
  • CRF-based NER loss + cross-entropy RE loss
  • Epoch-level evaluation on dev set
  • Best-model checkpointing
"""

import os
import time
import json
import torch
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
from seqeval.metrics import (
    classification_report as ner_report,
    f1_score as ner_f1,
)
from sklearn.metrics import (
    classification_report as re_report,
    f1_score as re_f1,
)

from config import (
    DEVICE, NEID2TYPE, REID2TYPE, NUM_NER_LABELS,
    CHECKPOINT_DIR, LOG_DIR,
    LEARNING_RATE, WEIGHT_DECAY, MAX_GRAD_NORM,
    NER_LOSS_WEIGHT, RE_LOSS_WEIGHT,
    PLM_LR, GRU_LR, HEAD_LR,
)


# ============================================================================
# Metrics helpers
# ============================================================================
def _ids_to_ner_tags(ids: list, id2label: dict) -> list:
    """Convert integer ids back to BIO string tags, skipping padding (0)."""
    return [id2label.get(i, "O") for i in ids if i != 0]


def compute_ner_metrics(
    all_preds: list, all_labels: list, attention_masks: list, id2label: dict
):
    """Compute seqeval NER metrics (entity-level P / R / F1)."""
    pred_tags, true_tags = [], []
    for preds, labels, mask in zip(all_preds, all_labels, attention_masks):
        p_tags, t_tags = [], []
        for p, t, m in zip(preds, labels, mask):
            if m == 1 and t != 0:  # skip padding
                p_tags.append(id2label.get(p, "O"))
                t_tags.append(id2label.get(t, "O"))
        if p_tags:
            pred_tags.append(p_tags)
            true_tags.append(t_tags)
    f1 = ner_f1(true_tags, pred_tags, average="weighted", zero_division=0)
    report = ner_report(true_tags, pred_tags, zero_division=0)
    return f1, report


def compute_re_metrics(all_preds: list, all_labels: list, id2label: dict):
    """Compute sklearn RE metrics (relation-level P / R / F1)."""
    target_names = [id2label[i] for i in sorted(id2label.keys()) if i != 0]
    # Filter out null (0) if present
    preds_f = [p for p, l in zip(all_preds, all_labels) if l != 0]
    labels_f = [l for l in all_labels if l != 0]
    f1 = re_f1(labels_f, preds_f, average="weighted", zero_division=0)
    report = re_report(
        labels_f, preds_f, target_names=target_names,
        zero_division=0, labels=list(range(1, len(id2label))),
    )
    return f1, report


# ============================================================================
# Single epoch routines
# ============================================================================
def train_one_epoch(model, loader, optimiser, scheduler, device):
    model.train()
    total_loss, total_ner, total_re = 0.0, 0.0, 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            entity_pair_mask=batch["entity_pair_mask"],
            entity_type_ids=batch["entity_type_ids"],
            ner_labels=batch["ner_labels"],
            re_labels=batch["re_labels"],
        )

        loss = (
            NER_LOSS_WEIGHT * outputs["ner_loss"]
            + RE_LOSS_WEIGHT * outputs["re_loss"]
        )

        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimiser.step()
        scheduler.step()

        total_loss += loss.item()
        total_ner += outputs["ner_loss"].item()
        total_re += outputs["re_loss"].item()
        n_batches += 1
        
        pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

    return {
        "loss": total_loss / n_batches,
        "ner_loss": total_ner / n_batches,
        "re_loss": total_re / n_batches,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total_ner_loss, total_re_loss = 0.0, 0.0, 0.0
    n_batches = 0

    all_ner_preds, all_ner_labels, all_masks = [], [], []
    all_re_preds, all_re_labels = [], []

    pbar = tqdm(loader, desc="Evaluating", leave=False)
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            entity_pair_mask=batch["entity_pair_mask"],
            entity_type_ids=batch["entity_type_ids"],
            ner_labels=batch["ner_labels"],
            re_labels=batch["re_labels"],
        )

        loss = (
            NER_LOSS_WEIGHT * outputs["ner_loss"]
            + RE_LOSS_WEIGHT * outputs["re_loss"]
        )
        total_loss += loss.item()
        total_ner_loss += outputs["ner_loss"].item()
        total_re_loss += outputs["re_loss"].item()
        n_batches += 1

        # NER: CRF decode
        ner_decoded = model.decode_ner(
            outputs["ner_emissions"], batch["attention_mask"]
        )
        all_ner_preds.extend(ner_decoded)
        all_ner_labels.extend(batch["ner_labels"].cpu().tolist())
        all_masks.extend(batch["attention_mask"].cpu().tolist())

        # RE: argmax
        re_preds = model.predict_re(outputs["re_logits"])
        all_re_preds.extend(re_preds.cpu().tolist())
        all_re_labels.extend(batch["re_labels"].cpu().tolist())

    # Metrics
    ner_f1_score, ner_rep = compute_ner_metrics(
        all_ner_preds, all_ner_labels, all_masks, NEID2TYPE
    )
    re_f1_score, re_rep = compute_re_metrics(
        all_re_preds, all_re_labels, REID2TYPE
    )

    return {
        "loss": total_loss / n_batches,
        "ner_loss": total_ner_loss / n_batches,
        "re_loss": total_re_loss / n_batches,
        "ner_f1": ner_f1_score,
        "re_f1": re_f1_score,
        "ner_report": ner_rep,
        "re_report": re_rep,
    }


# ============================================================================
# Checkpoint helpers (resume support)
# ============================================================================
RESUME_CKPT = os.path.join(CHECKPOINT_DIR, "resume_checkpoint.pt")


def save_resume_checkpoint(
    model, optimiser, scheduler, epoch, best_f1, history, path=RESUME_CKPT
):
    """Save full training state so training can be resumed later."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimiser_state_dict": optimiser.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_f1": best_f1,
            "history": history,
        },
        path,
    )


def load_resume_checkpoint(model, optimiser, scheduler, device, path=RESUME_CKPT):
    """Load a previously saved training state. Returns (start_epoch, best_f1, history)."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimiser.load_state_dict(ckpt["optimiser_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = ckpt["epoch"] + 1  # resume from next epoch
    best_f1 = ckpt["best_f1"]
    history = ckpt["history"]
    return start_epoch, best_f1, history


# ============================================================================
# Full training driver
# ============================================================================
def train(
    model,
    train_loader,
    dev_loader,
    num_epochs: int,
    device=DEVICE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    resume: bool = False,
):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    model.to(device)

    # [IMPROVED] Differential Learning Rates
    # PLM (pretrained) needs slow fine-tuning to preserve learned knowledge.
    # BiGRU and task heads are randomly initialized and need faster learning.
    param_groups = [
        {"params": model.plm.parameters(),                 "lr": PLM_LR},
        {"params": model.bigru.parameters(),               "lr": GRU_LR},
        {"params": model.ner_projection.parameters(),      "lr": HEAD_LR},
        {"params": model.crf.parameters(),                 "lr": HEAD_LR},
        {"params": model.entity_attention.parameters(),    "lr": HEAD_LR},
        {"params": model.entity_type_embedding.parameters(),"lr": HEAD_LR},
        {"params": model.re_classifier.parameters(),       "lr": HEAD_LR},
    ]
    optimiser = AdamW(param_groups, weight_decay=weight_decay)
    total_steps = len(train_loader) * num_epochs
    scheduler = OneCycleLR(
        optimiser, max_lr=[PLM_LR, GRU_LR, HEAD_LR, HEAD_LR, HEAD_LR, HEAD_LR, HEAD_LR],
        total_steps=total_steps, pct_start=0.1
    )

    best_f1 = 0.0
    history = []
    start_epoch = 1

    # ── Resume from checkpoint if requested ────────────────────────────
    if resume and os.path.exists(RESUME_CKPT):
        start_epoch, best_f1, history = load_resume_checkpoint(
            model, optimiser, scheduler, device
        )
        print(f"\n✓ Resumed from epoch {start_epoch - 1} (best Avg-F1={best_f1:.4f})")
        print(f"  Continuing training from epoch {start_epoch} to {num_epochs}\n")
    elif resume:
        print("\n⚠ No resume checkpoint found — starting from scratch.\n")

    for epoch in range(start_epoch, num_epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_loader, optimiser, scheduler, device)
        dev_metrics = evaluate(model, dev_loader, device)

        elapsed = time.time() - t0
        avg_f1 = (dev_metrics["ner_f1"] + dev_metrics["re_f1"]) / 2

        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train L={train_metrics['loss']:.4f} "
            f"(NER={train_metrics['ner_loss']:.4f}, RE={train_metrics['re_loss']:.4f}) | "
            f"Dev L={dev_metrics['loss']:.4f} "
            f"NER-F1={dev_metrics['ner_f1']:.4f} RE-F1={dev_metrics['re_f1']:.4f} "
            f"Avg-F1={avg_f1:.4f} | {elapsed:.1f}s"
        )

        entry = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "dev_loss": dev_metrics["loss"],
            "dev_ner_f1": dev_metrics["ner_f1"],
            "dev_re_f1": dev_metrics["re_f1"],
            "dev_avg_f1": avg_f1,
        }
        history.append(entry)

        # Save best model (weights only — for inference)
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ New best model saved (Avg-F1={best_f1:.4f})")

        # Save resume checkpoint (full state — every epoch)
        save_resume_checkpoint(model, optimiser, scheduler, epoch, best_f1, history)

        # Print detailed reports every 5 epochs
        if epoch % 5 == 0 or epoch == num_epochs:
            print("\n── NER Classification Report ──")
            print(dev_metrics["ner_report"])
            print("── RE Classification Report ──")
            print(dev_metrics["re_report"])

    # Save training history
    hist_path = os.path.join(LOG_DIR, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining complete. Best Avg-F1 = {best_f1:.4f}")
    print(f"History saved to {hist_path}")

    return history
