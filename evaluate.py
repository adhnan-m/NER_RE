"""
TIJERE Evaluation
=================
Standalone evaluation script for testing a trained TIJERE model
on the held-out test set with detailed per-class metrics.
"""

import os
import torch
import json
from typing import Optional

from config import DEVICE, CHECKPOINT_DIR, NEID2TYPE, REID2TYPE, BATCH_SIZE, MAX_SEQ_LEN
from data_utils import RoBERTaEncoder, load_json, build_samples, TIJEREDataset, TEST_FILE
from model import TIJERE
from trainer import evaluate

from torch.utils.data import DataLoader


def run_evaluation(
    checkpoint_path: Optional[str] = None,
    test_file: str = TEST_FILE,
    batch_size: int = BATCH_SIZE,
    device=DEVICE,
):
    """Load a checkpoint and evaluate on the test set."""

    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

    if not os.path.exists(test_file):
        raise FileNotFoundError(
            f"Test file not found: {test_file}. Run `python main.py prepare` first."
        )

    # Load model
    print(f"Loading model from {checkpoint_path} …")
    model = TIJERE()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)

    # Build test data
    encoder = RoBERTaEncoder()
    test_data = load_json(test_file)
    print(f"Test samples (raw sentences): {len(test_data)}")

    print("Building test samples …")
    test_arrays = build_samples(test_data, encoder, MAX_SEQ_LEN)
    test_loader = DataLoader(
        TIJEREDataset(test_arrays),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
    )
    print(f"Test samples (entity pairs): {len(test_arrays['re_labels'])}")

    # Evaluate
    print("\nEvaluating …\n")
    metrics = evaluate(model, test_loader, device)

    print("=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"  Loss:     {metrics['loss']:.4f}")
    print(f"  NER Loss: {metrics['ner_loss']:.4f}")
    print(f"  RE  Loss: {metrics['re_loss']:.4f}")
    print(f"  NER F1:   {metrics['ner_f1']:.4f}")
    print(f"  RE  F1:   {metrics['re_f1']:.4f}")
    print(f"  Avg F1:   {(metrics['ner_f1'] + metrics['re_f1']) / 2:.4f}")
    print()
    print("── NER Classification Report ──")
    print(metrics["ner_report"])
    print("── RE Classification Report ──")
    print(metrics["re_report"])

    return metrics


if __name__ == "__main__":
    run_evaluation()
