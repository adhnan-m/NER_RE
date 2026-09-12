"""
High-Consistency Annotation Filter — Phase A, Module 3

Source: Paper 1 (Jiang et al., 2025), Section 3.3

Computes self-consistency (SC) scores at entity-level and sample-level,
then applies two-stage threshold filtering and voting aggregation to
select the most reliable entity annotations.

Input:  N annotation sets (from Reliable Data Annotator) for one sample
Output: High-consistency annotated sample with filtered, aggregated entities
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple


class HighConsistencyFilter:
    """
    Two-stage threshold filtering and annotation aggregation.

    Implements Paper 1, Section 3.3:
    1. Entity-level SC score: frequency of each (entity, type) across N rounds
    2. Sample-level SC score: average of entity-level SC scores
    3. Entity-level threshold filtering: discard entities with SC < θ_entity
    4. Sample-level threshold filtering: discard samples with SC < θ_sample
    5. Voting aggregation: select highest-vote entities as final annotations
    """

    def __init__(
        self,
        entity_threshold: float = 0.5,
        sample_threshold: float = 0.5,
    ):
        self.entity_threshold = entity_threshold
        self.sample_threshold = sample_threshold

    def compute_entity_sc_scores(
        self,
        annotations: List[List[Dict[str, str]]],
    ) -> Dict[Tuple[str, str], float]:
        """
        Compute entity-level self-consistency scores.

        For each unique (entity, type) pair, count how many of the N rounds
        it appeared in and divide by N.

        r_i^j = (1/N) * Σ_k 1_{e_i^j}(k)

        Args:
            annotations: List of N annotation sets (each is list of {entity, type}).

        Returns:
            Dict mapping (entity_text, entity_type) → SC score ∈ [0, 1].
        """
        N = len(annotations)
        if N == 0:
            return {}

        # Count appearances of each (entity, type) pair across rounds
        entity_counts: Counter = Counter()
        for round_annotations in annotations:
            # Use set to count each entity only once per round
            unique_in_round = set()
            for ann in round_annotations:
                key = (ann["entity"], ann["type"])
                unique_in_round.add(key)
            for key in unique_in_round:
                entity_counts[key] += 1

        # Compute SC scores
        sc_scores = {key: count / N for key, count in entity_counts.items()}
        return sc_scores

    def compute_sample_sc_score(
        self,
        entity_sc_scores: Dict[Tuple[str, str], float],
    ) -> float:
        """
        Compute sample-level self-consistency score.

        R_i = (1/n) * Σ_j r_i^j

        Returns:
            Average of all entity-level SC scores for this sample.
        """
        if not entity_sc_scores:
            return 0.0
        return sum(entity_sc_scores.values()) / len(entity_sc_scores)

    def filter_and_aggregate(
        self,
        text: str,
        annotations: List[List[Dict[str, str]]],
    ) -> Optional[Dict]:
        """
        Apply two-stage threshold filtering and voting aggregation.

        Steps:
        1. Compute entity-level SC scores
        2. Filter entities with SC < θ_entity
        3. Compute sample-level SC score from filtered entities
        4. If sample SC < θ_sample, discard entire sample
        5. For remaining entities, select via voting (highest count, then highest SC)

        Args:
            text: Original CTI text.
            annotations: N annotation sets from ReliableDataAnnotator.

        Returns:
            Filtered and aggregated annotation dict, or None if sample is discarded.
            Format: {
                "text": str,
                "entities": [{"entity": str, "type": str, "sc_score": float}, ...],
                "sample_sc_score": float
            }
        """
        # Step 1: Compute entity-level SC scores
        entity_sc = self.compute_entity_sc_scores(annotations)

        # Step 2: Entity-level filtering
        filtered_entities = {
            key: sc for key, sc in entity_sc.items()
            if sc >= self.entity_threshold
        }

        if not filtered_entities:
            return None

        # Step 3: Compute sample-level SC score from filtered entities
        sample_sc = sum(filtered_entities.values()) / len(filtered_entities)

        # Step 4: Sample-level filtering
        if sample_sc < self.sample_threshold:
            return None

        # Step 5: Voting aggregation — select entities that passed filtering
        # For entities with the same text but different types, pick highest SC
        entity_text_to_best: Dict[str, Dict] = {}
        for (entity_text, entity_type), sc in filtered_entities.items():
            if entity_text not in entity_text_to_best or sc > entity_text_to_best[entity_text]["sc_score"]:
                entity_text_to_best[entity_text] = {
                    "entity": entity_text,
                    "type": entity_type,
                    "sc_score": sc,
                }

        # Also find character-level spans in the original text
        final_entities = []
        for entity_info in entity_text_to_best.values():
            entity_text_val = entity_info["entity"]
            # Find all occurrences in text
            start = 0
            while True:
                idx = text.find(entity_text_val, start)
                if idx == -1:
                    break
                final_entities.append({
                    "entity": entity_text_val,
                    "type": entity_info["type"],
                    "start": idx,
                    "end": idx + len(entity_text_val),
                    "sc_score": entity_info["sc_score"],
                })
                start = idx + len(entity_text_val)

        return {
            "text": text,
            "entities": final_entities,
            "sample_sc_score": sample_sc,
        }

    def process_batch(
        self,
        texts: List[str],
        batch_annotations: List[List[List[Dict[str, str]]]],
    ) -> List[Dict]:
        """
        Process a batch of samples through the filter.

        Returns:
            List of successfully filtered samples (samples that fail are excluded).
        """
        results = []
        discarded = 0

        for text, annotations in zip(texts, batch_annotations):
            result = self.filter_and_aggregate(text, annotations)
            if result is not None:
                results.append(result)
            else:
                discarded += 1

        if discarded > 0:
            print(f"[HCF] Discarded {discarded}/{len(texts)} low-consistency samples")

        return results
