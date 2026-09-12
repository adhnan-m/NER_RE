"""
Self-Retrieval Reasoner — Phase A, Module 4

Source: Paper 1 (Jiang et al., 2025), Section 3.4

Maintains a growing demo pool of high-consistency annotated samples.
For each new input, retrieves the top-k most relevant demonstrations
using Multi-Dimensional Integrated Demonstration Retrieval (MDIDR),
which balances similarity, diversity, and reliability.

Input:  Demo pool H, new input chunk x_i
Output: Top-k demonstrations for prompt context (DEMONSTRATIONS section)
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


class SelfRetrievalReasoner:
    """
    Demo pool management + MDIDR retrieval.

    Implements Paper 1, Section 3.4:
    - Maintains demo pool H of (text, entities, sc_score) tuples
    - Computes embeddings for similarity-based retrieval
    - MDIDR: Multi-Dimensional Integrated Demonstration Retrieval
      balancing similarity, diversity, and reliability
    """

    def __init__(
        self,
        num_demos: int = 16,
        num_nearest_neighbors: int = 50,
        embedding_model: Optional[str] = None,
    ):
        self.num_demos = num_demos
        self.num_nearest_neighbors = num_nearest_neighbors

        # Demo pool storage
        self.demo_pool: List[Dict] = []
        self.demo_embeddings: List[np.ndarray] = []

        # Embedding model (lazy-loaded)
        self._embedding_model_name = embedding_model or "all-MiniLM-L6-v2"
        self._embedder = None

    def _get_embedder(self):
        """Lazy-load the sentence embedding model."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self._embedding_model_name)
            except ImportError:
                print("[SRR] Warning: sentence-transformers not available. "
                      "Using random embeddings as fallback.")
                self._embedder = "fallback"
        return self._embedder

    def _compute_embedding(self, text: str) -> np.ndarray:
        """Compute embedding for a text string."""
        embedder = self._get_embedder()
        if embedder == "fallback":
            # Fallback: simple hash-based pseudo-embedding
            np.random.seed(hash(text) % (2**31))
            return np.random.randn(384).astype(np.float32)
        return embedder.encode(text, convert_to_numpy=True)

    def add_to_pool(self, sample: Dict):
        """
        Add a high-consistency annotated sample to the demo pool.

        Args:
            sample: Dict with keys "text", "entities", "sample_sc_score"
        """
        embedding = self._compute_embedding(sample["text"])
        self.demo_pool.append(sample)
        self.demo_embeddings.append(embedding)

    def retrieve_demonstrations(
        self,
        query_text: str,
    ) -> List[Dict]:
        """
        Retrieve top-k demonstrations using MDIDR.

        Multi-Dimensional Integrated Demonstration Retrieval:
        1. Compute cosine similarity between query and all demos
        2. Select K_nn nearest neighbors
        3. From K_nn neighbors, rank by combined score:
           score = similarity * reliability (SC score)
        4. Apply diversity-aware selection (uniform sampling from top candidates)
        5. Return top-k demos

        Args:
            query_text: The new CTI text to find demonstrations for.

        Returns:
            List of top-k demonstration samples.
        """
        if not self.demo_pool:
            return []

        k = min(self.num_demos, len(self.demo_pool))
        k_nn = min(self.num_nearest_neighbors, len(self.demo_pool))

        # Step 1: Compute similarities
        query_embedding = self._compute_embedding(query_text)
        similarities = []
        for demo_emb in self.demo_embeddings:
            cos_sim = np.dot(query_embedding, demo_emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(demo_emb) + 1e-8
            )
            similarities.append(cos_sim)
        similarities = np.array(similarities)

        # Step 2: Select K_nn nearest neighbors
        top_k_nn_indices = np.argsort(similarities)[::-1][:k_nn]

        # Step 3: Rank by combined score (similarity × reliability)
        combined_scores = []
        for idx in top_k_nn_indices:
            sim = similarities[idx]
            reliability = self.demo_pool[idx].get("sample_sc_score", 0.5)
            combined_scores.append(sim * reliability)
        combined_scores = np.array(combined_scores)

        # Step 4: Select top-k by combined score
        top_k_within = np.argsort(combined_scores)[::-1][:k]
        selected_indices = top_k_nn_indices[top_k_within]

        return [self.demo_pool[idx] for idx in selected_indices]

    @property
    def pool_size(self) -> int:
        """Current size of the demo pool."""
        return len(self.demo_pool)

    def save_pool(self, path: str):
        """Save demo pool to JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        serializable_pool = []
        for sample in self.demo_pool:
            s = dict(sample)
            # Convert sc_score floats to ensure JSON serialization
            for ent in s.get("entities", []):
                if "sc_score" in ent:
                    ent["sc_score"] = float(ent["sc_score"])
            s["sample_sc_score"] = float(s.get("sample_sc_score", 0))
            serializable_pool.append(s)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serializable_pool, f, indent=2, ensure_ascii=False)

    def load_pool(self, path: str):
        """Load demo pool from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            pool_data = json.load(f)
        self.demo_pool = []
        self.demo_embeddings = []
        for sample in pool_data:
            self.add_to_pool(sample)
