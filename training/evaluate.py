"""
Evaluation Metrics for NER and RE

Computes Precision, Recall, F1 for both tasks:
- NER: Entity-level evaluation using seqeval (strict span + type matching)
- RE: Relation classification accuracy, P/R/F1

Following TIJERE Section 3.5.1:
- NER: An entity is correct only if both span and type match
- RE: A relation is correct when entity pair and relation type match
"""

import sys
import os
from typing import Dict, List

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ID_TO_RELATION


def evaluate_ner(
    true_labels: List[List[str]],
    pred_labels: List[List[str]],
) -> Dict[str, float]:
    """
    Evaluate NER predictions using seqeval-style entity-level metrics.

    An entity is correctly extracted only if both its span (B-/I- boundaries)
    and type are accurately identified.

    Args:
        true_labels: List of true BIO label sequences (strings).
        pred_labels: List of predicted BIO label sequences (strings).

    Returns:
        Dict with precision, recall, f1, accuracy.
    """
    try:
        from seqeval.metrics import (
            precision_score,
            recall_score,
            f1_score,
            accuracy_score as seq_accuracy,
        )
        precision = precision_score(true_labels, pred_labels)
        recall = recall_score(true_labels, pred_labels)
        f1 = f1_score(true_labels, pred_labels)

        # Token-level accuracy
        total_correct = 0
        total_tokens = 0
        for true_seq, pred_seq in zip(true_labels, pred_labels):
            for t, p in zip(true_seq, pred_seq):
                total_tokens += 1
                if t == p:
                    total_correct += 1
        accuracy = total_correct / max(total_tokens, 1)

    except ImportError:
        # Fallback: simple token-level metrics
        all_true = [label for seq in true_labels for label in seq]
        all_pred = [label for seq in pred_labels for label in seq]
        accuracy = accuracy_score(all_true, all_pred)
        p, r, f, _ = precision_recall_fscore_support(
            all_true, all_pred, average="weighted", zero_division=0
        )
        precision, recall, f1 = p, r, f

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def evaluate_re(
    true_labels: List[int],
    pred_labels: List[int],
    exclude_no_relation: bool = True,
) -> Dict[str, float]:
    """
    Evaluate RE predictions.

    A relationship is correctly extracted when both the entity pair
    and the corresponding relation type are correctly identified.

    Args:
        true_labels: List of true relation label IDs.
        pred_labels: List of predicted relation label IDs.
        exclude_no_relation: If True, exclude "noRelation" (ID 0) from metrics.

    Returns:
        Dict with precision, recall, f1, accuracy.
    """
    if not true_labels:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

    if exclude_no_relation:
        # Filter out noRelation pairs for metric computation
        filtered_true = []
        filtered_pred = []
        for t, p in zip(true_labels, pred_labels):
            if t != 0 or p != 0:  # Keep if either has a real relation
                filtered_true.append(t)
                filtered_pred.append(p)

        if filtered_true:
            true_labels_eval = filtered_true
            pred_labels_eval = filtered_pred
        else:
            true_labels_eval = true_labels
            pred_labels_eval = pred_labels
    else:
        true_labels_eval = true_labels
        pred_labels_eval = pred_labels

    accuracy = accuracy_score(true_labels_eval, pred_labels_eval)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels_eval,
        pred_labels_eval,
        average="weighted",
        zero_division=0,
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def print_detailed_report(
    ner_true: List[List[str]],
    ner_pred: List[List[str]],
    re_true: List[int],
    re_pred: List[int],
):
    """Print detailed classification reports for both tasks."""
    print("\n" + "="*60)
    print("NER EVALUATION REPORT")
    print("="*60)

    try:
        from seqeval.metrics import classification_report as seq_report
        print(seq_report(ner_true, ner_pred))
    except ImportError:
        all_true = [l for seq in ner_true for l in seq]
        all_pred = [l for seq in ner_pred for l in seq]
        labels = sorted(set(all_true) | set(all_pred))
        print(classification_report(all_true, all_pred, labels=labels, zero_division=0))

    if re_true and re_pred:
        print("\n" + "="*60)
        print("RE EVALUATION REPORT")
        print("="*60)

        # Map IDs to names
        target_names = [ID_TO_RELATION.get(i, str(i)) for i in sorted(set(re_true) | set(re_pred))]
        labels = sorted(set(re_true) | set(re_pred))
        print(classification_report(
            re_true, re_pred,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        ))
