"""
TIJERE Trainer — Phase B, Joint NER+RE Training Loop

Source: TIJERE (Mouiche & Saad, 2025), Section 3.5.1

Joint training with:
- Combined loss: L = α·L_NER + β·L_RE (Eq. 10)
- Differential learning rates: lower LR for pretrained SecureBERT+
- Gradient clipping for stable training
- Validation-based model selection
"""

import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ID_TO_LABEL, ID_TO_RELATION
from models.tijere_model import TIJEREModel
from data.dataset import TIJEREDataset, collate_fn
from training.evaluate import evaluate_ner, evaluate_re


class TIJERETrainer:
    """
    Joint NER+RE trainer for the TIJERE model.

    Implements the training procedure from TIJERE Section 3.5.1:
    - 70/15/15 train/val/test split (handled externally)
    - SecureBERT+-BiGRU-CRF + MSLR/EDF architecture
    - Joint optimization of NER (CRF) and RE (cross-entropy)
    """

    def __init__(
        self,
        model: TIJEREModel,
        train_dataset: TIJEREDataset,
        val_dataset: Optional[TIJEREDataset] = None,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        encoder_learning_rate: float = 1e-5,
        num_epochs: int = 4,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        model_save_dir: str = "checkpoints",
        device: Optional[str] = None,
    ):
        self.model = model
        self.num_epochs = num_epochs
        self.max_grad_norm = max_grad_norm
        self.model_save_dir = model_save_dir

        # Device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=True if self.device.type == "cuda" else False,
        )

        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,
            )

        # Optimizer with differential learning rates
        # Lower LR for pretrained SecureBERT+ encoder
        encoder_params = list(model.encoder.parameters())
        encoder_param_ids = set(id(p) for p in encoder_params)
        other_params = [p for p in model.parameters() if id(p) not in encoder_param_ids]

        self.optimizer = AdamW([
            {"params": encoder_params, "lr": encoder_learning_rate},
            {"params": other_params, "lr": learning_rate},
        ], weight_decay=weight_decay)

        # Learning rate scheduler
        total_steps = len(self.train_loader) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)
        self.scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps,
        )

        # Tracking
        self.best_val_f1 = 0.0
        self.training_history = []

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_ner_loss = 0.0
        total_re_loss = 0.0
        num_batches = 0

        progress = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.num_epochs}",
            leave=True,
        )

        for batch in progress:
            # Move to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            ner_labels = batch["ner_labels"].to(self.device)
            entity_mask_e1 = batch["entity_mask_e1"].to(self.device)
            entity_mask_e2 = batch["entity_mask_e2"].to(self.device)
            entity_type_e1 = batch["entity_type_e1"].to(self.device)
            entity_type_e2 = batch["entity_type_e2"].to(self.device)
            relation_labels = batch["relation_label"].to(self.device)
            has_re = batch["has_re"]

            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                ner_labels=ner_labels,
                entity_mask_e1=entity_mask_e1,
                entity_mask_e2=entity_mask_e2,
                entity_type_e1=entity_type_e1,
                entity_type_e2=entity_type_e2,
                relation_labels=relation_labels,
            )

            loss = outputs["loss"]
            if loss is None:
                continue

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )

            self.optimizer.step()
            self.scheduler.step()

            # Track losses
            total_loss += loss.item()
            if outputs.get("ner_loss") is not None:
                total_ner_loss += outputs["ner_loss"].item()
            if outputs.get("re_loss") is not None:
                total_re_loss += outputs["re_loss"].item()
            num_batches += 1

            progress.set_postfix({
                "loss": f"{loss.item():.4f}",
                "ner": f"{outputs.get('ner_loss', torch.tensor(0)).item():.4f}",
                "re": f"{outputs.get('re_loss', torch.tensor(0)).item():.4f}",
            })

        avg_loss = total_loss / max(num_batches, 1)
        avg_ner = total_ner_loss / max(num_batches, 1)
        avg_re = total_re_loss / max(num_batches, 1)

        return {
            "loss": avg_loss,
            "ner_loss": avg_ner,
            "re_loss": avg_re,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation and compute metrics."""
        if self.val_loader is None:
            return {}

        self.model.eval()

        all_ner_preds = []
        all_ner_labels = []
        all_re_preds = []
        all_re_labels = []
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            ner_labels = batch["ner_labels"].to(self.device)
            entity_mask_e1 = batch["entity_mask_e1"].to(self.device)
            entity_mask_e2 = batch["entity_mask_e2"].to(self.device)
            entity_type_e1 = batch["entity_type_e1"].to(self.device)
            entity_type_e2 = batch["entity_type_e2"].to(self.device)
            relation_labels = batch["relation_label"].to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                ner_labels=ner_labels,
                entity_mask_e1=entity_mask_e1,
                entity_mask_e2=entity_mask_e2,
                entity_type_e1=entity_type_e1,
                entity_type_e2=entity_type_e2,
                relation_labels=relation_labels,
            )

            if outputs.get("loss") is not None:
                total_loss += outputs["loss"].item()

            # Collect NER predictions
            ner_preds_batch = outputs["ner_predictions"]  # List of lists
            masks = attention_mask.cpu().tolist()
            labels = ner_labels.cpu().tolist()

            for pred_seq, label_seq, mask_seq in zip(ner_preds_batch, labels, masks):
                pred_labels = []
                true_labels = []
                for p, l, m in zip(pred_seq, label_seq, mask_seq):
                    if m == 1:
                        pred_labels.append(ID_TO_LABEL.get(p, "O"))
                        true_labels.append(ID_TO_LABEL.get(l, "O"))
                all_ner_preds.append(pred_labels)
                all_ner_labels.append(true_labels)

            # Collect RE predictions
            if "re_predictions" in outputs:
                re_preds = outputs["re_predictions"].cpu().tolist()
                re_labels_batch = relation_labels.cpu().tolist()
                all_re_preds.extend(re_preds)
                all_re_labels.extend(re_labels_batch)

            num_batches += 1

        # Compute metrics
        metrics = {"val_loss": total_loss / max(num_batches, 1)}

        ner_metrics = evaluate_ner(all_ner_labels, all_ner_preds)
        metrics.update({f"ner_{k}": v for k, v in ner_metrics.items()})

        if all_re_preds:
            re_metrics = evaluate_re(all_re_labels, all_re_preds)
            metrics.update({f"re_{k}": v for k, v in re_metrics.items()})

        return metrics

    def train(self) -> List[Dict]:
        """
        Full training loop.

        Returns:
            Training history (list of epoch metrics).
        """
        os.makedirs(self.model_save_dir, exist_ok=True)
        print(f"[Trainer] Training on {self.device}")
        print(f"[Trainer] Train samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"[Trainer] Val samples: {len(self.val_loader.dataset)}")

        for epoch in range(self.num_epochs):
            start_time = time.time()

            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate()

            elapsed = time.time() - start_time

            # Combine metrics
            epoch_metrics = {
                "epoch": epoch + 1,
                "time_seconds": elapsed,
                **train_metrics,
                **val_metrics,
            }
            self.training_history.append(epoch_metrics)

            # Print summary
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.num_epochs} completed in {elapsed:.1f}s")
            print(f"  Train Loss: {train_metrics['loss']:.4f} "
                  f"(NER: {train_metrics['ner_loss']:.4f}, RE: {train_metrics['re_loss']:.4f})")
            if val_metrics:
                print(f"  Val Loss:   {val_metrics.get('val_loss', 0):.4f}")
                print(f"  NER F1:     {val_metrics.get('ner_f1', 0):.4f}")
                print(f"  RE F1:      {val_metrics.get('re_f1', 0):.4f}")

                # Save best model
                current_f1 = (
                    val_metrics.get("ner_f1", 0) + val_metrics.get("re_f1", 0)
                ) / 2
                if current_f1 > self.best_val_f1:
                    self.best_val_f1 = current_f1
                    best_path = os.path.join(self.model_save_dir, "best_model.pt")
                    torch.save(self.model.state_dict(), best_path)
                    print(f"  * New best model saved (avg F1: {current_f1:.4f})")

            print(f"{'='*60}\n")

        # Save final model
        final_path = os.path.join(self.model_save_dir, "final_model.pt")
        torch.save(self.model.state_dict(), final_path)
        print(f"[Trainer] Final model saved to {final_path}")

        return self.training_history
