"""Unicode and Azerbaijani casing helpers for AzLingua."""

import unicodedata

_AZ_CASE = str.maketrans({"I": "ı", "İ": "i"})


def normalize_unicode(text: str) -> str:
    """Return NFC text, preserving case, punctuation and whitespace."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return unicodedata.normalize("NFC", text)


def lowercase_az(text: str) -> str:
    """Lowercase Azerbaijani text, including decomposed dotted capital I."""
    normalized = normalize_unicode(text)
    return normalize_unicode(normalized.translate(_AZ_CASE).lower())


def comparison_key(text: str) -> str:
    """Build a duplicate-matching key without changing the source text."""
    return " ".join(lowercase_az(text).split())
