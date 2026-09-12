"""
Phase A Pipeline — Orchestrates the full ZS-SI-CTINER pipeline

Source: Paper 1 (Jiang et al., 2025), Algorithm 1

Coordinates all four modules in the self-improving loop:
  1. Domain Knowledge Extractor → KNOWLEDGE section
  2. Reliable Data Annotator → N annotation sets
  3. High-Consistency Filter → filtered, aggregated entities
  4. Self-Retrieval Reasoner → growing demo pool + demo retrieval

Processes input CTI text chunks iteratively, building the demo pool
as each sample is successfully annotated, creating the self-improving cycle.

Input:  List of unlabeled CTI text chunks
Output: High-quality pseudo-labeled data [(text, entities, types)]
"""

import json
import os
from typing import Dict, List, Optional

from tqdm import tqdm

from .domain_knowledge_extractor import DomainKnowledgeExtractor
from .reliable_data_annotator import ReliableDataAnnotator
from .high_consistency_filter import HighConsistencyFilter
from .self_retrieval_reasoner import SelfRetrievalReasoner
from .bio_label_converter import BIOLabelConverter


class PhaseAPipeline:
    """
    Full ZS-SI-CTINER pipeline for generating pseudo-labeled CTI data.

    This implements the self-improving cycle from Paper 1:
    1. First chunks have no demonstrations (pool is empty)
    2. High-consistency annotations are added to the demo pool
    3. Later chunks benefit from better demonstrations → better annotations
    4. Progressively improving NER quality across the corpus
    """

    def __init__(
        self,
        llm_model: str = "mistral",
        llm_base_url: str = "http://localhost:11434",
        num_sampling_rounds: int = 10,
        temperature: float = 0.7,
        num_demos: int = 16,
        num_nearest_neighbors: int = 50,
        entity_threshold: float = 0.5,
        sample_threshold: float = 0.5,
        tokenizer_name: str = "ehsanaghaei/SecureBERT_Plus",
    ):
        self.knowledge_extractor = DomainKnowledgeExtractor(
            llm_model=llm_model,
            llm_base_url=llm_base_url,
        )
        self.annotator = ReliableDataAnnotator(
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            num_sampling_rounds=num_sampling_rounds,
            temperature=temperature,
        )
        self.filter = HighConsistencyFilter(
            entity_threshold=entity_threshold,
            sample_threshold=sample_threshold,
        )
        self.reasoner = SelfRetrievalReasoner(
            num_demos=num_demos,
            num_nearest_neighbors=num_nearest_neighbors,
        )
        self.bio_converter = BIOLabelConverter(tokenizer_name=tokenizer_name)

        self._knowledge: Optional[Dict[str, str]] = None

    def _ensure_knowledge(self, knowledge_path: Optional[str] = None):
        """Generate or load domain knowledge."""
        if self._knowledge is not None:
            return

        if knowledge_path and os.path.exists(knowledge_path):
            self._knowledge = self.knowledge_extractor.load_knowledge(knowledge_path)
            print(f"[Phase A] Loaded domain knowledge from {knowledge_path}")
        else:
            print("[Phase A] Generating domain knowledge via LLM...")
            self._knowledge = self.knowledge_extractor.extract_knowledge()
            if knowledge_path:
                self.knowledge_extractor.save_knowledge(self._knowledge, knowledge_path)
                print(f"[Phase A] Saved domain knowledge to {knowledge_path}")

    def process_corpus(
        self,
        texts: List[str],
        knowledge_path: Optional[str] = None,
        output_dir: str = "data/pseudo_labeled",
    ) -> List[Dict]:
        """
        Process an unlabeled CTI corpus through the full self-improving pipeline.

        This is the main entry point for Phase A.

        Args:
            texts: List of cleaned CTI text chunks.
            knowledge_path: Path to load/save domain knowledge JSON.
            output_dir: Directory to save pseudo-labeled output.

        Returns:
            List of pseudo-labeled samples with BIO labels.
        """
        # Step 1: Generate/load domain knowledge
        self._ensure_knowledge(knowledge_path)

        # Step 2: Process each text chunk iteratively
        successful_samples = []
        total = len(texts)

        print(f"[Phase A] Processing {total} CTI text chunks...")
        for idx, text in enumerate(tqdm(texts, desc="Phase A: Annotating")):
            # Retrieve demonstrations from growing demo pool
            demonstrations = self.reasoner.retrieve_demonstrations(text)

            # Annotate N times
            annotations = self.annotator.annotate_sample(
                text, self._knowledge, demonstrations
            )

            # Filter and aggregate
            result = self.filter.filter_and_aggregate(text, annotations)

            if result is not None:
                # Add to demo pool (self-improving loop)
                self.reasoner.add_to_pool(result)
                successful_samples.append(result)

        print(f"[Phase A] Successfully annotated {len(successful_samples)}/{total} samples")
        print(f"[Phase A] Demo pool size: {self.reasoner.pool_size}")

        # Step 3: Convert all successful samples to BIO labels
        print("[Phase A] Converting to BIO labels...")
        bio_samples = self.bio_converter.convert_batch(successful_samples)

        # Step 4: Save output
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "pseudo_labeled_data.json")
        serializable = []
        for s in bio_samples:
            entry = {
                "text": s["text"],
                "entities": s["entities"],
                "bio_labels": s["bio_labels"],
                "sample_sc_score": float(s.get("sample_sc_score", 0)),
            }
            serializable.append(entry)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        print(f"[Phase A] Saved pseudo-labeled data to {output_path}")

        # Save demo pool
        pool_path = os.path.join(output_dir, "demo_pool.json")
        self.reasoner.save_pool(pool_path)

        return bio_samples
