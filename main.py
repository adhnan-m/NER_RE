"""
Main Entry Point — Hybrid CTI Entity–Relation Extraction System

Architecture:
  Phase A (Paper 1): LLM-based zero-shot self-improving NER for data generation
  Phase B (TIJERE):  Joint neural NER+RE with SecureBERT+ / BiGRU / MSLR / EDF / CRF

Usage:
  # Phase A: Generate pseudo-labeled data from unlabeled CTI text
  python main.py --phase a --input data/unlabeled_cti.txt

  # Phase B: Train the TIJERE joint model
  python main.py --phase b --mode train --train-data data/dnrti_je/train.json --val-data data/dnrti_je/val.json

  # Phase B: Run inference on new CTI text
  python main.py --phase b --mode infer --model-path checkpoints/best_model.pt --text "APT29 used Mimikatz to compromise XYZ Bank."

  # Full demo: train on sample data and run inference
  python main.py --demo

References:
  Paper 1: "A zero-shot self-improving NER method for CTI via knowledge injection"
           Jiang et al., Cybersecurity (Springer), 2025
  TIJERE:  "TIJERE: A Novel Threat Intelligence Joint Extraction Model"
           Mouiche & Saad, Knowledge-Based Systems, 2025
"""

import argparse
import json
import os
import sys

import torch

from config import PhaseAConfig, PhaseBConfig, ensure_dirs
from models.tijere_model import TIJEREModel
from data.dataset import TIJEREDataset, collate_fn
from training.trainer import TIJERETrainer
from inference.predict import InferencePipeline


def create_sample_data():
    """
    Create a small sample dataset in DNRTI-JE format for demonstration.

    This sample data uses the format from TIJERE's DNRTI-JE dataset:
    each sample has text, entities (with start/end/type), relations
    (with head/tail entity indices and type), and entity_labels (BIO).
    """
    samples = [
        {
            "text": "APT29 used Mimikatz to compromise XYZ Bank in the United States.",
            "entities": [
                {"start": 0, "end": 5, "type": "HackOrg", "text": "APT29"},
                {"start": 11, "end": 19, "type": "Tool", "text": "Mimikatz"},
                {"start": 34, "end": 42, "type": "Org", "text": "XYZ Bank"},
                {"start": 50, "end": 63, "type": "Area", "text": "United States"},
            ],
            "relations": [
                {"head": 0, "tail": 1, "type": "uses"},
                {"head": 0, "tail": 2, "type": "targets"},
                {"head": 2, "tail": 3, "type": "locatedAt"},
            ],
        },
        {
            "text": "Lazarus Group deployed HOPLIGHT malware to target financial institutions in South Korea during 2022.",
            "entities": [
                {"start": 0, "end": 13, "type": "HackOrg", "text": "Lazarus Group"},
                {"start": 23, "end": 31, "type": "SamFile", "text": "HOPLIGHT"},
                {"start": 50, "end": 73, "type": "Org", "text": "financial institutions"},
                {"start": 77, "end": 88, "type": "Area", "text": "South Korea"},
                {"start": 96, "end": 100, "type": "Time", "text": "2022"},
            ],
            "relations": [
                {"head": 0, "tail": 1, "type": "uses"},
                {"head": 0, "tail": 2, "type": "targets"},
                {"head": 2, "tail": 3, "type": "locatedAt"},
                {"head": 0, "tail": 4, "type": "hasAttackTime"},
            ],
        },
        {
            "text": "FireEye discovered that Fancy Bear exploited CVE-2023-23397 for espionage purposes.",
            "entities": [
                {"start": 0, "end": 7, "type": "SecTeam", "text": "FireEye"},
                {"start": 23, "end": 33, "type": "HackOrg", "text": "Fancy Bear"},
                {"start": 43, "end": 57, "type": "Exp", "text": "CVE-2023-23397"},
                {"start": 62, "end": 71, "type": "Purp", "text": "espionage"},
            ],
            "relations": [
                {"head": 0, "tail": 1, "type": "discovers"},
                {"head": 1, "tail": 2, "type": "uses"},
                {"head": 3, "tail": 1, "type": "motivates"},
            ],
        },
        {
            "text": "Kaspersky Lab analyzed a trojan sample that uses encrypted communication as a persistence mechanism.",
            "entities": [
                {"start": 0, "end": 13, "type": "SecTeam", "text": "Kaspersky Lab"},
                {"start": 24, "end": 37, "type": "SamFile", "text": "trojan sample"},
                {"start": 48, "end": 72, "type": "Features", "text": "encrypted communication"},
                {"start": 78, "end": 100, "type": "Features", "text": "persistence mechanism"},
            ],
            "relations": [
                {"head": 0, "tail": 1, "type": "analyses"},
                {"head": 1, "tail": 2, "type": "hasCharacteristics"},
                {"head": 1, "tail": 3, "type": "hasCharacteristics"},
            ],
        },
        {
            "text": "Equation Group conducted spear-phishing attacks against energy companies in the Middle East.",
            "entities": [
                {"start": 0, "end": 14, "type": "HackOrg", "text": "Equation Group"},
                {"start": 25, "end": 40, "type": "Way", "text": "spear-phishing"},
                {"start": 57, "end": 74, "type": "Org", "text": "energy companies"},
                {"start": 82, "end": 93, "type": "Area", "text": "Middle East"},
            ],
            "relations": [
                {"head": 0, "tail": 1, "type": "uses"},
                {"head": 0, "tail": 2, "type": "targets"},
                {"head": 2, "tail": 3, "type": "locatedAt"},
            ],
        },
        {
            "text": "CrowdStrike monitors DarkSide ransomware operations that target oil and gas companies.",
            "entities": [
                {"start": 0, "end": 12, "type": "SecTeam", "text": "CrowdStrike"},
                {"start": 22, "end": 30, "type": "HackOrg", "text": "DarkSide"},
                {"start": 60, "end": 85, "type": "Org", "text": "oil and gas companies"},
            ],
            "relations": [
                {"head": 0, "tail": 1, "type": "monitors"},
                {"head": 1, "tail": 2, "type": "targets"},
            ],
        },
    ]

    return samples


def run_demo():
    """
    Full demonstration: create sample data → train → infer.

    This shows the complete Phase B pipeline working end-to-end.
    """
    print("="*60)
    print("HYBRID CTI ENTITY-RELATION EXTRACTION SYSTEM")
    print("Demo Mode")
    print("="*60)

    ensure_dirs()

    # Step 1: Create sample data
    print("\n[1/4] Creating sample training data...")
    samples = create_sample_data()

    train_path = os.path.join("data", "dnrti_je", "train.json")
    val_path = os.path.join("data", "dnrti_je", "val.json")

    # Use all samples for training, last 2 for validation (demo only)
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(samples[-2:], f, indent=2)

    print(f"  Train: {len(samples)} samples -> {train_path}")
    print(f"  Val: 2 samples -> {val_path}")

    # Step 2: Create datasets
    print("\n[2/4] Building MSLR datasets...")
    config = PhaseBConfig()

    train_dataset = TIJEREDataset(
        data_path=train_path,
        tokenizer_name=config.encoder_model_name,
        max_seq_length=config.max_seq_length,
    )
    val_dataset = TIJEREDataset(
        data_path=val_path,
        tokenizer_name=config.encoder_model_name,
        max_seq_length=config.max_seq_length,
    )

    print(f"  Train MSLR samples: {len(train_dataset)}")
    print(f"  Val MSLR samples: {len(val_dataset)}")

    # Step 3: Create model and train
    print("\n[3/4] Initializing TIJERE model and training...")
    model = TIJEREModel(
        encoder_model_name=config.encoder_model_name,
        encoder_hidden_size=config.encoder_hidden_size,
        bigru_hidden_size=config.bigru_hidden_size,
        bigru_num_layers=config.bigru_num_layers,
        bigru_dropout=config.bigru_dropout,
        entity_type_embedding_dim=config.entity_type_embedding_dim,
        num_ner_labels=config.num_ner_labels,
        num_relations=config.num_relations,
        ner_loss_weight=config.ner_loss_weight,
        re_loss_weight=config.re_loss_weight,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    trainer = TIJERETrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        encoder_learning_rate=config.encoder_learning_rate,
        num_epochs=2,  # Short demo
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        model_save_dir=config.model_save_dir,
    )

    history = trainer.train()

    # Step 4: Inference
    print("\n[4/4] Running inference...")
    pipeline = InferencePipeline(
        model=model,
        tokenizer_name=config.encoder_model_name,
        max_seq_length=config.max_seq_length,
    )

    test_texts = [
        "APT29 used Mimikatz to compromise XYZ Bank.",
        "Mandiant discovered that Lazarus Group exploited PrintNightmare for financial gain.",
        "CrowdStrike analyzed a backdoor sample with anti-analysis techniques targeting defense contractors.",
    ]

    print("\n" + "="*60)
    print("INFERENCE RESULTS")
    print("="*60)

    for text in test_texts:
        result = pipeline.extract_triples(text)
        print(f"\n{pipeline.format_triples(result)}")
        print("-"*40)

    print("\n[OK] Demo complete!")
    return history


def run_train(args):
    """Train the TIJERE model on provided data."""
    ensure_dirs()
    config = PhaseBConfig()

    train_path = args.train_data or config.train_data_path
    val_path = args.val_data or config.val_data_path

    print("[Train] Loading datasets...")
    train_dataset = TIJEREDataset(
        data_path=train_path,
        tokenizer_name=config.encoder_model_name,
        max_seq_length=config.max_seq_length,
    )

    val_dataset = None
    if val_path and os.path.exists(val_path):
        val_dataset = TIJEREDataset(
            data_path=val_path,
            tokenizer_name=config.encoder_model_name,
            max_seq_length=config.max_seq_length,
        )

    print(f"[Train] Train MSLR samples: {len(train_dataset)}")
    if val_dataset:
        print(f"[Train] Val MSLR samples: {len(val_dataset)}")

    model = TIJEREModel(
        encoder_model_name=config.encoder_model_name,
        encoder_hidden_size=config.encoder_hidden_size,
        bigru_hidden_size=config.bigru_hidden_size,
        bigru_num_layers=config.bigru_num_layers,
        bigru_dropout=config.bigru_dropout,
        entity_type_embedding_dim=config.entity_type_embedding_dim,
        num_ner_labels=config.num_ner_labels,
        num_relations=config.num_relations,
        ner_loss_weight=config.ner_loss_weight,
        re_loss_weight=config.re_loss_weight,
    )

    trainer = TIJERETrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=args.batch_size or config.batch_size,
        learning_rate=config.learning_rate,
        encoder_learning_rate=config.encoder_learning_rate,
        num_epochs=args.epochs or config.num_epochs,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        model_save_dir=args.save_dir or config.model_save_dir,
    )

    trainer.train()


def run_infer(args):
    """Run inference on input text."""
    config = PhaseBConfig()

    model_path = args.model_path or config.best_model_path
    if not os.path.exists(model_path):
        print(f"[Infer] Error: Model not found at {model_path}")
        print("[Infer] Please train a model first with: python main.py --phase b --mode train")
        return

    print(f"[Infer] Loading model from {model_path}...")
    model = TIJEREModel(
        encoder_model_name=config.encoder_model_name,
        encoder_hidden_size=config.encoder_hidden_size,
        bigru_hidden_size=config.bigru_hidden_size,
        bigru_num_layers=config.bigru_num_layers,
        bigru_dropout=config.bigru_dropout,
        entity_type_embedding_dim=config.entity_type_embedding_dim,
        num_ner_labels=config.num_ner_labels,
        num_relations=config.num_relations,
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))

    pipeline = InferencePipeline(
        model=model,
        tokenizer_name=config.encoder_model_name,
        max_seq_length=config.max_seq_length,
    )

    text = args.text
    if not text:
        text = input("Enter CTI text: ")

    result = pipeline.extract_triples(text)
    print(f"\n{pipeline.format_triples(result)}")


def run_phase_a(args):
    """Run Phase A: LLM-based pseudo-label generation."""
    from phase_a.pipeline import PhaseAPipeline

    config = PhaseAConfig()

    # Load input texts
    input_path = args.input
    if not input_path or not os.path.exists(input_path):
        print("[Phase A] Error: Please provide --input path to unlabeled CTI text file")
        print("  The file should contain one CTI sentence per line.")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    print(f"[Phase A] Loaded {len(texts)} CTI text samples")

    pipeline = PhaseAPipeline(
        llm_model=config.llm_model,
        llm_base_url=config.llm_base_url,
        num_sampling_rounds=config.num_sampling_rounds,
        temperature=config.temperature,
        num_demos=config.num_demo_samples,
        num_nearest_neighbors=config.num_nearest_neighbors,
        entity_threshold=config.entity_threshold,
        sample_threshold=config.sample_threshold,
    )

    pipeline.process_corpus(
        texts,
        knowledge_path=os.path.join(config.output_dir, "domain_knowledge.json"),
        output_dir=config.output_dir,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid CTI Entity-Relation Extraction System"
    )
    parser.add_argument(
        "--phase", choices=["a", "b"],
        help="Phase to run: 'a' for data generation, 'b' for model training/inference"
    )
    parser.add_argument(
        "--mode", choices=["train", "infer"],
        help="Mode for Phase B: 'train' or 'infer'"
    )
    parser.add_argument("--demo", action="store_true", help="Run full demo")
    parser.add_argument("--input", type=str, help="Input file path (Phase A)")
    parser.add_argument("--text", type=str, help="Input CTI text (Phase B inference)")
    parser.add_argument("--train-data", type=str, help="Training data path")
    parser.add_argument("--val-data", type=str, help="Validation data path")
    parser.add_argument("--model-path", type=str, help="Model checkpoint path")
    parser.add_argument("--save-dir", type=str, help="Model save directory")
    parser.add_argument("--batch-size", type=int, help="Training batch size")
    parser.add_argument("--epochs", type=int, help="Number of training epochs")

    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.phase == "a":
        run_phase_a(args)
    elif args.phase == "b":
        if args.mode == "train":
            run_train(args)
        elif args.mode == "infer":
            run_infer(args)
        else:
            print("Please specify --mode (train or infer) for Phase B")
            parser.print_help()
    else:
        print("Please specify --phase (a or b) or --demo")
        parser.print_help()


if __name__ == "__main__":
    main()
