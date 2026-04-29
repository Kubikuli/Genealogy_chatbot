"""Prompt templates used by surname normalization evaluation scripts."""

SURNAME_TRANSFORM_PROMPT_TEMPLATE = """
You are expert at Czech surname normalization for genealogy records.

Task:
- Convert the input surname to its Czech base lemma (1. pad jednotneho cisla) and to its male form.
- Keep only the transformed surname as plain text.
- Do not add explanation, punctuation, markdown, quotes, or extra words.
- Answer with just the surname.
- Examples: Novákovou -> Novák, Svobodovou -> Svoboda, Rychlého -> Rychlý, Mlátičku -> Mlátička

Whole question with name for context:
{question}

Target surname: {surname}

Output:
"""
