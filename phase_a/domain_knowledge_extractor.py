"""
Domain Knowledge Extractor — Phase A, Module 1

Source: Paper 1 (Jiang et al., 2025), Section 3.1

Uses the LLM to automatically generate domain-specific NER knowledge
statements for each entity type. This knowledge is injected into
subsequent annotation prompts to bridge the gap between general LLM
capabilities and cybersecurity-specific entity understanding.

Input:  Entity type set T, seed examples S, knowledge base KB
Output: Knowledge statements W_t for each entity type t ∈ T
"""

import json
import os
from typing import Dict, List, Optional

import ollama


# ── Default seed examples for DNRTI-JE entity types ──────────
DEFAULT_SEED_EXAMPLES: Dict[str, List[str]] = {
    "HackOrg": ["APT29", "Lazarus Group", "Fancy Bear", "Equation Group", "DarkSide"],
    "OffAct": ["phishing campaign", "brute-force attack", "watering hole attack", "supply chain attack"],
    "SamFile": ["payload.exe", "backdoor.dll", "dropper.bin", "trojan_sample.elf"],
    "SecTeam": ["FireEye", "Kaspersky Lab", "CrowdStrike", "Mandiant", "Microsoft Threat Intelligence"],
    "Tool": ["Mimikatz", "Cobalt Strike", "Metasploit", "PsExec", "BloodHound"],
    "Time": ["January 2023", "Q3 2022", "mid-2021", "early 2020"],
    "Purp": ["espionage", "financial gain", "data exfiltration", "disruption of services"],
    "Area": ["United States", "Eastern Europe", "Middle East", "South Korea"],
    "Org": ["SolarWinds", "Colonial Pipeline", "Bank of Bangladesh", "Sony Pictures"],
    "Way": ["spear-phishing", "credential stuffing", "zero-day exploitation", "lateral movement"],
    "Exp": ["CVE-2021-44228", "EternalBlue", "CVE-2023-23397", "PrintNightmare"],
    "Features": ["encrypted communication", "polymorphic code", "anti-analysis techniques", "persistence mechanism"],
}

# ── Default KB descriptions (from STIX, CAPEC, CVE frameworks) ──
DEFAULT_KB_DESCRIPTIONS: Dict[str, str] = {
    "HackOrg": "A hacker organization or advanced persistent threat (APT) group that conducts cyberattacks. These entities represent threat actor groups identified by security researchers, often named with alphanumeric designations (e.g., APT29) or aliases (e.g., Cozy Bear).",
    "OffAct": "An offensive action or attack activity conducted by threat actors. These describe specific malicious operations such as campaigns, intrusions, or attack waves targeting particular victims or sectors.",
    "SamFile": "A sample file or malware specimen analyzed by security researchers. These are specific file artifacts (executables, libraries, scripts) associated with malware families or attack campaigns.",
    "SecTeam": "A security team, cybersecurity company, or research organization that investigates and reports on threat activities. These entities discover, track, and publish findings about threat actors.",
    "Tool": "A hacking tool, malware, or software utility used by threat actors during cyberattacks. These include both legitimate tools repurposed for attacks (e.g., PsExec) and purpose-built malware (e.g., Mimikatz).",
    "Time": "A temporal reference indicating when an attack, campaign, or event occurred. These can be specific dates, date ranges, quarters, or relative time expressions.",
    "Purp": "The purpose, motivation, or objective behind a cyberattack or campaign. Common motivations include espionage, financial gain, sabotage, and hacktivism.",
    "Area": "A geographic area, region, or country relevant to the threat intelligence context. This includes target regions, attacker origin regions, or affected areas.",
    "Org": "An organization, company, institution, or sector that is a target or victim of cyberattacks. These represent the affected parties in threat intelligence reports.",
    "Way": "An attack method, technique, or tactic used by threat actors. These describe HOW attacks are carried out, aligned with frameworks like MITRE ATT&CK.",
    "Exp": "An exploit or vulnerability used in cyberattacks. These include CVE identifiers, named vulnerabilities, and zero-day exploits leveraged by threat actors.",
    "Features": "Characteristics, attributes, or behavioral features of malware, tools, or attack techniques. These describe technical properties such as encryption methods, evasion techniques, or persistence mechanisms.",
}


class DomainKnowledgeExtractor:
    """
    Generates domain-specific NER knowledge for each entity type
    using the LLM's knowledge generation capability.

    Implements Paper 1, Section 3.1:
    W_t = LLM(T, S_t, KB_t) for each entity type t
    """

    def __init__(
        self,
        llm_model: str = "mistral",
        llm_base_url: str = "http://localhost:11434",
        seed_examples: Optional[Dict[str, List[str]]] = None,
        kb_descriptions: Optional[Dict[str, str]] = None,
    ):
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url
        self.client = ollama.Client(host=llm_base_url)
        self.seed_examples = seed_examples or DEFAULT_SEED_EXAMPLES
        self.kb_descriptions = kb_descriptions or DEFAULT_KB_DESCRIPTIONS

    def _build_knowledge_prompt(self, entity_type: str) -> str:
        """Build a prompt that instructs the LLM to generate NER knowledge
        for a specific entity type."""
        examples = self.seed_examples.get(entity_type, [])
        kb_desc = self.kb_descriptions.get(entity_type, "")

        examples_str = ", ".join(f'"{e}"' for e in examples)

        prompt = f"""You are a cybersecurity threat intelligence expert.

TASK: Generate a concise knowledge statement that would help a named entity recognition (NER) system identify entities of type "{entity_type}" in cyber threat intelligence reports.

BACKGROUND KNOWLEDGE:
{kb_desc}

EXAMPLES of "{entity_type}" entities:
{examples_str}

INSTRUCTIONS:
1. Describe what "{entity_type}" entities look like in CTI text.
2. List distinctive textual patterns, naming conventions, and contextual clues.
3. Explain how to distinguish "{entity_type}" from similar entity types.
4. Keep the statement concise (3-5 sentences).

OUTPUT FORMAT:
Provide ONLY the knowledge statement, no preamble or explanation."""

        return prompt

    def extract_knowledge(self, entity_types: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Generate domain knowledge for each entity type.

        Args:
            entity_types: List of entity types to generate knowledge for.
                         Defaults to all DNRTI-JE entity types.

        Returns:
            Dictionary mapping entity type → knowledge statement string.
        """
        if entity_types is None:
            entity_types = list(self.seed_examples.keys())

        knowledge: Dict[str, str] = {}

        for etype in entity_types:
            prompt = self._build_knowledge_prompt(etype)
            try:
                response = self.client.chat(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.3},  # Low temperature for factual output
                )
                knowledge[etype] = response["message"]["content"].strip()
            except Exception as e:
                # Fallback to KB description if LLM call fails
                print(f"[DKE] Warning: LLM call failed for {etype}: {e}")
                knowledge[etype] = self.kb_descriptions.get(etype, f"Entities of type {etype}.")

        return knowledge

    def save_knowledge(self, knowledge: Dict[str, str], output_path: str):
        """Save extracted knowledge to JSON file."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, indent=2, ensure_ascii=False)

    def load_knowledge(self, path: str) -> Dict[str, str]:
        """Load previously extracted knowledge from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
