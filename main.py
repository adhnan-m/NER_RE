"""
TIJERE — Main Entry Point
==========================
Usage:
    python main.py prepare              # Split dataset into train/dev/test
    python main.py train                # Train the joint NER+RE model
    python main.py train --resume       # Resume training from last checkpoint
    python main.py evaluate             # Evaluate on test set
    python main.py predict "text"       # Run inference on a sentence
"""

import sys
import os
import torch
import random
import numpy as np

from config import (
    SEED, DEVICE, BATCH_SIZE, NUM_EPOCHS, MAX_SEQ_LEN,
    CHECKPOINT_DIR, DATA_DIR, LOG_DIR,
)


def set_seed(seed: int = SEED):
    """Reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cmd_prepare():
    """Split the DNRTI-JE dataset into train / dev / test."""
    from data_utils import prepare_splits
    prepare_splits()


def cmd_train(resume: bool = False):
    """Train the TIJERE model."""
    from data_utils import RoBERTaEncoder, get_dataloaders
    from model import TIJERE
    from trainer import train

    set_seed()

    encoder = RoBERTaEncoder()
    train_loader, dev_loader, _ = get_dataloaders(
        batch_size=BATCH_SIZE, encoder=encoder, max_len=MAX_SEQ_LEN
    )

    model = TIJERE()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: TIJERE")
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Device:           {DEVICE}")
    print()

    train(model, train_loader, dev_loader, num_epochs=NUM_EPOCHS, device=DEVICE, resume=resume)


def cmd_evaluate():
    """Evaluate the best model on the test set."""
    from evaluate import run_evaluation
    run_evaluation()


def cmd_predict(text: str):
    """Run inference on a single sentence."""
    from inference import load_model, predict
    from data_utils import RoBERTaEncoder

    model = load_model()
    encoder = RoBERTaEncoder()
    result = predict(model, text, encoder=encoder)

    print("\n" + "=" * 60)
    print("PREDICTION")
    print("=" * 60)
    print(f"Text: {result['text']}\n")

    if result["entities"]:
        print("Entities:")
        for i, ent in enumerate(result["entities"]):
            print(f"  [{i}] {ent['text']:30s}  ({ent['type']})")
    else:
        print("No entities found.")

    if result["relations"]:
        print("\nRelations:")
        for rel in result["relations"]:
            print(
                f"  {rel['head']} ({rel['head_type']}) "
                f"──[{rel['relation']}]──▶ "
                f"{rel['tail']} ({rel['tail_type']})"
            )
    else:
        print("\nNo relations found.")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "prepare":
        cmd_prepare()
    elif command == "train":
        resume = "--resume" in sys.argv
        cmd_train(resume=resume)
    elif command == "evaluate":
        cmd_evaluate()
    elif command == "predict":
        if len(sys.argv) < 3:
            print("Usage: python main.py predict \"Your threat intel sentence here\"")
            sys.exit(1)
        text = " ".join(sys.argv[2:])
        cmd_predict(text)
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
