"""
Prompting strategies for structured entity-relation extraction.

Each strategy returns a prompt string and an optional Ollama `format` spec.
The strategies are designed to isolate the effect of:
  1. No schema guidance (naive)
  2. Schema in prompt text only
  3. Ollama constrained decoding via `format` parameter
  4. Few-shot examples + schema
"""

import json
from typing import Optional, Tuple

# ── The target JSON schema ────────────────────────────────────────────

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Canonical entity name"},
                    "type": {
                        "type": "string",
                        "description": "Entity type (Person, Organization, Jurisdiction, Court, Statute, Case, Regulation, LegalConcept, Document, Date, Other)",
                    },
                },
                "required": ["name", "type"],
            },
        },
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Subject entity name"},
                    "predicate": {"type": "string", "description": "Relationship type (snake_case verb phrase)"},
                    "object": {"type": "string", "description": "Object entity name or literal value"},
                },
                "required": ["subject", "predicate", "object"],
            },
        },
    },
    "required": ["entities", "triples"],
}

SCHEMA_STR = json.dumps(EXTRACTION_SCHEMA, indent=2)


# ── Few-shot examples ────────────────────────────────────────────────

FEW_SHOT_EXAMPLE_1_TEXT = (
    "The Securities and Exchange Commission fined Trident Capital $500,000 for "
    "failing to disclose material conflicts of interest to investors under the "
    "Investment Advisers Act of 1940."
)
FEW_SHOT_EXAMPLE_1_OUTPUT = json.dumps(
    {
        "entities": [
            {"name": "Securities and Exchange Commission", "type": "Organization"},
            {"name": "Trident Capital", "type": "Organization"},
            {"name": "Investment Advisers Act of 1940", "type": "Statute"},
        ],
        "triples": [
            {"subject": "Securities and Exchange Commission", "predicate": "fined", "object": "Trident Capital"},
            {"subject": "Trident Capital", "predicate": "failed_to_disclose", "object": "material conflicts of interest"},
            {"subject": "Securities and Exchange Commission", "predicate": "enforced", "object": "Investment Advisers Act of 1940"},
        ],
    },
    indent=2,
)

FEW_SHOT_EXAMPLE_2_TEXT = (
    "In the merger agreement, Apex Pharmaceuticals agreed to acquire BioVista "
    "Therapeutics for $4.2 billion. Skadden, Arps, Slate, Meagher & Flom served "
    "as legal counsel to Apex, while Wachtell, Lipton, Rosen & Katz represented "
    "BioVista. The deal required approval by the Federal Trade Commission."
)
FEW_SHOT_EXAMPLE_2_OUTPUT = json.dumps(
    {
        "entities": [
            {"name": "Apex Pharmaceuticals", "type": "Organization"},
            {"name": "BioVista Therapeutics", "type": "Organization"},
            {"name": "Skadden, Arps, Slate, Meagher & Flom", "type": "Organization"},
            {"name": "Wachtell, Lipton, Rosen & Katz", "type": "Organization"},
            {"name": "Federal Trade Commission", "type": "Organization"},
        ],
        "triples": [
            {"subject": "Apex Pharmaceuticals", "predicate": "acquiring", "object": "BioVista Therapeutics"},
            {"subject": "Skadden, Arps, Slate, Meagher & Flom", "predicate": "represented", "object": "Apex Pharmaceuticals"},
            {"subject": "Wachtell, Lipton, Rosen & Katz", "predicate": "represented", "object": "BioVista Therapeutics"},
            {"subject": "Apex Pharmaceuticals", "predicate": "subject_to_approval_by", "object": "Federal Trade Commission"},
        ],
    },
    indent=2,
)


# ── Strategy implementations ─────────────────────────────────────────


def strategy_naive(text: str) -> Tuple[str, Optional[dict]]:
    """Strategy 1: Naive — ask for JSON with no schema guidance."""
    prompt = f"""Extract all entities and their relationships from the following text.
Return the result as a JSON object with "entities" and "triples" arrays.

Text:
{text}

Return only valid JSON, nothing else."""
    return prompt, None


def strategy_schema_in_prompt(text: str) -> Tuple[str, Optional[dict]]:
    """Strategy 2: Include the full JSON schema in the prompt."""
    prompt = f"""Extract all entities and their relationships from the following text.
Return the result as a JSON object conforming to this exact schema:

{SCHEMA_STR}

Entity types should be one of: Person, Organization, Jurisdiction, Court, Statute, Case, Regulation, LegalConcept, Document, Date, Other.
Predicates should be snake_case verb phrases (e.g., "filed_suit_against", "governed_by", "represented").

Text:
{text}

Return only the JSON object, no additional text."""
    return prompt, None


def strategy_ollama_constrained(text: str) -> Tuple[str, Optional[dict]]:
    """Strategy 3: Use Ollama's format parameter for constrained JSON output."""
    prompt = f"""Extract all entities and their relationships from the following text.
Return entities with their types and relationship triples (subject, predicate, object).

Entity types: Person, Organization, Jurisdiction, Court, Statute, Case, Regulation, LegalConcept, Document, Date, Other.
Predicates: use snake_case verb phrases (e.g., "filed_suit_against", "governed_by").

Text:
{text}"""
    return prompt, EXTRACTION_SCHEMA


def strategy_few_shot(text: str) -> Tuple[str, Optional[dict]]:
    """Strategy 4: Few-shot examples + schema in prompt."""
    prompt = f"""Extract all entities and their relationships from a text passage.
Return a JSON object with "entities" and "triples" arrays.

Entity types: Person, Organization, Jurisdiction, Court, Statute, Case, Regulation, LegalConcept, Document, Date, Other.
Predicates: snake_case verb phrases (e.g., "filed_suit_against", "governed_by", "represented").

## Example 1

Text: {FEW_SHOT_EXAMPLE_1_TEXT}

Output:
{FEW_SHOT_EXAMPLE_1_OUTPUT}

## Example 2

Text: {FEW_SHOT_EXAMPLE_2_TEXT}

Output:
{FEW_SHOT_EXAMPLE_2_OUTPUT}

## Your Task

Text: {text}

Output:"""
    return prompt, None


# ── Registry ─────────────────────────────────────────────────────────

STRATEGIES = {
    "naive": strategy_naive,
    "schema_in_prompt": strategy_schema_in_prompt,
    "ollama_constrained": strategy_ollama_constrained,
    "few_shot": strategy_few_shot,
}


def get_strategy_names():
    return list(STRATEGIES.keys())


def build_prompt(strategy_name: str, text: str) -> Tuple[str, Optional[dict]]:
    """Build prompt and optional format spec for a given strategy."""
    return STRATEGIES[strategy_name](text)
