"""
WH Question Classification Module
Provides functionality to classify Portuguese questions as WH-type or other.
"""

from .classifier import (
    classify_question,
    normalize_text,
    WH_PATTERNS
)

__all__ = [
    'classify_question',
    'normalize_text',
    'WH_PATTERNS'
]
