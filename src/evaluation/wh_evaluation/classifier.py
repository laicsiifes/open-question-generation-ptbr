"""
Core classification logic for WH questions in Portuguese.
"""

import re
from typing import Literal

# Portuguese WH question patterns
# All patterns use ^ to match at the start of the question
WH_PATTERNS = [
    r'^quem\b',           # who
    r'^(o que|que)\b',    # what
    r'^(qual|quais)\b',   # which
    r'^quando\b',         # when
    r'^onde\b',           # where
    r'^(por que|por quê|porque)\b',  # why
    r'^como\b',           # how
    r'^(quanto|quanta|quantos|quantas)\b'  # how much/many
]


def normalize_text(text: str) -> str:
    """
    Normalize text: lowercase and remove extra spaces.

    Args:
        text: Input text to normalize

    Returns:
        Normalized text with lowercase and single spaces
    """
    if not text:
        return ""
    return ' '.join(text.lower().split())


def classify_question(question: str) -> Literal['WH', 'other']:
    """
    Classify a question as 'WH' or 'other' based on the first word.

    A question is classified as 'WH' if it starts with a Portuguese WH-word:
    - quem (who)
    - o que, que (what)
    - qual, quais (which)
    - quando (when)
    - onde (where)
    - por que, por quê, porque (why)
    - como (how)
    - quanto, quanta, quantos, quantas (how much/many)

    Args:
        question: The question text to classify

    Returns:
        'WH' if the question starts with a WH-word, 'other' otherwise

    Examples:
        >>> classify_question("Quem é o autor?")
        'WH'
        >>> classify_question("O que aconteceu?")
        'WH'
        >>> classify_question("É verdade que...")
        'other'
    """
    if not question:
        return 'other'

    normalized = normalize_text(question)

    for pattern in WH_PATTERNS:
        if re.search(pattern, normalized, re.IGNORECASE):
            return 'WH'

    return 'other'
