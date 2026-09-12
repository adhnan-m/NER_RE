"""
Reliable Data Annotator — Phase A, Module 2

Source: Paper 1 (Jiang et al., 2025), Section 3.2

Calls the LLM N times on the same input text with a structured prompt
(based on Co-STAR framework) to generate multiple annotation sets.
The multiple samplings capture the variance/randomness of LLM outputs,
enabling subsequent self-consistency scoring.

Input:  CTI text + prompt (KNOWLEDGE + OBJECTIVE + STYLE + DEMONSTRATIONS + INPUT + OUTPUT)
Output: N sets of entity annotation predictions for the same input
"""

import json
import re
from typing import Dict, List, Optional, Tuple

import ollama


class ReliableDataAnnotator:
    """
    Multi-round LLM annotation with structured Co-STAR prompts.

    Implements Paper 1, Section 3.2:
    - Constructs prompts with 6 sections: KNOWLEDGE, OBJECTIVE, STYLE,
      DEMONSTRATIONS, INPUT, OUTPUT
    - Calls LLM N times per sample at temperature T
    - Collects N annotation sets for self-consistency scoring
    """

    def __init__(
        self,
        llm_model: str = "mistral",
        llm_base_url: str = "http://localhost:11434",
        num_sampling_rounds: int = 10,
        temperature: float = 0.7,
        entity_types: Optional[List[str]] = None,
    ):
        self.llm_model = llm_model
        self.client = ollama.Client(host=llm_base_url)
        self.num_sampling_rounds = num_sampling_rounds
        self.temperature = temperature
        self.entity_types = entity_types or [
            "HackOrg", "OffAct", "SamFile", "SecTeam", "Tool",
            "Time", "Purp", "Area", "Org", "Way", "Exp", "Features",
        ]

    def _build_annotation_prompt(
        self,
        text: str,
        knowledge: Dict[str, str],
        demonstrations: List[Dict] = None,
    ) -> str:
        """
        Build the full NER annotation prompt following Co-STAR framework.

        Sections:
        - KNOWLEDGE: Domain knowledge from DomainKnowledgeExtractor
        - OBJECTIVE: Entity types to identify
        - STYLE: Response style requirements
        - DEMONSTRATIONS: In-context learning examples (from Self-Retrieval Reasoner)
        - INPUT: The CTI text to annotate
        - OUTPUT: Required response format (JSON)
        """
        # KNOWLEDGE section
        knowledge_parts = []
        for etype, desc in knowledge.items():
            knowledge_parts.append(f"- {etype}: {desc}")
        knowledge_str = "\n".join(knowledge_parts)

        # OBJECTIVE section
        types_str = ", ".join(self.entity_types)

        # DEMONSTRATIONS section
        demo_str = ""
        if demonstrations:
            demo_parts = []
            for i, demo in enumerate(demonstrations, 1):
                demo_text = demo.get("text", "")
                demo_entities = demo.get("entities", [])
                entities_json = json.dumps(demo_entities, ensure_ascii=False)
                demo_parts.append(
                    f"Example {i}:\n"
                    f"Text: \"{demo_text}\"\n"
                    f"Entities: {entities_json}"
                )
            demo_str = "\n\n".join(demo_parts)

        prompt = f"""[KNOWLEDGE]
The following domain knowledge describes entity types in cyber threat intelligence:
{knowledge_str}

[OBJECTIVE]
Identify and extract all named entities from the input cyber threat intelligence text.
The entity types to recognize are: {types_str}

[STYLE]
Be rigorous and accurate. Only identify entities that clearly belong to one of the specified types.
Do not hallucinate entities. If uncertain, do not include the entity.

[DEMONSTRATIONS]
{demo_str if demo_str else "No demonstrations available."}

[INPUT]
"{text}"

[OUTPUT]
Return a JSON array of identified entities. Each entity must have:
- "entity": the exact text span as it appears in the input
- "type": one of the specified entity types

Format: [{{"entity": "...", "type": "..."}}, ...]
Return ONLY the JSON array, no other text."""

        return prompt

    def _parse_llm_response(self, response_text: str) -> List[Dict[str, str]]:
        """Parse LLM response to extract entity annotations."""
        # Try to find JSON array in the response
        try:
            # Try direct JSON parse first
            entities = json.loads(response_text.strip())
            if isinstance(entities, list):
                return [
                    e for e in entities
                    if isinstance(e, dict) and "entity" in e and "type" in e
                ]
        except json.JSONDecodeError:
            pass

        # Try to extract JSON array from mixed text
        json_match = re.search(r'\[.*?\]', response_text, re.DOTALL)
        if json_match:
            try:
                entities = json.loads(json_match.group())
                if isinstance(entities, list):
                    return [
                        e for e in entities
                        if isinstance(e, dict) and "entity" in e and "type" in e
                    ]
            except json.JSONDecodeError:
                pass

        return []

    def annotate_sample(
        self,
        text: str,
        knowledge: Dict[str, str],
        demonstrations: List[Dict] = None,
    ) -> List[List[Dict[str, str]]]:
        """
        Annotate a single CTI text sample N times.

        Args:
            text: The CTI text to annotate.
            knowledge: Domain knowledge dict from DomainKnowledgeExtractor.
            demonstrations: Optional list of demo samples for in-context learning.

        Returns:
            List of N annotation sets, each being a list of {entity, type} dicts.
        """
        prompt = self._build_annotation_prompt(text, knowledge, demonstrations)
        all_annotations = []

        for round_idx in range(self.num_sampling_rounds):
            try:
                response = self.client.chat(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": self.temperature},
                )
                response_text = response["message"]["content"]
                entities = self._parse_llm_response(response_text)

                # Validate entity types
                valid_entities = [
                    e for e in entities
                    if e.get("type") in self.entity_types
                ]
                all_annotations.append(valid_entities)

            except Exception as e:
                print(f"[RDA] Warning: LLM call failed (round {round_idx+1}): {e}")
                all_annotations.append([])

        return all_annotations

    def annotate_batch(
        self,
        texts: List[str],
        knowledge: Dict[str, str],
        demonstrations_per_text: Optional[List[List[Dict]]] = None,
    ) -> List[List[List[Dict[str, str]]]]:
        """
        Annotate a batch of CTI text samples.

        Returns:
            List of (N annotation sets) per text sample.
        """
        results = []
        for i, text in enumerate(texts):
            demos = None
            if demonstrations_per_text and i < len(demonstrations_per_text):
                demos = demonstrations_per_text[i]
            annotations = self.annotate_sample(text, knowledge, demos)
            results.append(annotations)
        return results
