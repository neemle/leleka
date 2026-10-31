"""textkit: small helpers for wrapping, truncating and counting text."""

from .casing import snake_case, title_case
from .stats import top_words, word_frequencies
from .words import count_words, truncate_words
from .wrap import wrap_text

__all__ = [
    "count_words",
    "snake_case",
    "title_case",
    "top_words",
    "truncate_words",
    "word_frequencies",
    "wrap_text",
]
