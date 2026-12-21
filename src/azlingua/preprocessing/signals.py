"""Preserve emoji sequences and identify conservative Azerbaijani negation cues."""

import re
from dataclasses import dataclass

import emoji

from .cleaning import clean_text
from .normalization import lowercase_az

# Curated surface forms. A cue does not establish sentiment or negation scope.
_PARTICLES = frozenset(
    "deyil deyildi deyiləm deyilsən deyilik deyilsiniz deyillər deyilmi "
    "deyiləmmi yox yoxdur yoxdu yoxmuş yoxam yoxsan".split()
)
_VERBS = frozenset(
    "bəyənmirəm bəyənmədim bəyənmir bəyənmədi bəyənmədik "
    "işləmir işləmədi işləmirdi işləməyib işləmirəm "
    "etmirəm etmədim etmir etmədi eləmirəm eləmir "
    "olmur olmadı olmayıb olmayacaq qalmadım qalmadı "
    "sevmirəm sevmədim istəmirəm istəmədim gəlmədi gəlmir "
    "açılmır açılmadı çatmadı çatdırılmadı almıram almadım "
    "razılaşmıram bilmirəm görmürəm".split()
)
_WORD = re.compile(r"[^\W\d_]+")


@dataclass(frozen=True)
class TextSignals:
    """Cleaned case-preserving text and ordered occurrences, including repeats."""

    text: str
    emojis: tuple[str, ...]
    negation_cues: tuple[str, ...]


def extract_emojis(text: str) -> tuple[str, ...]:
    """Keep recognized sequences in source order, including skin tones and ZWJ."""
    return tuple(item["emoji"] for item in emoji.emoji_list(text))


def negation_cues(text: str) -> tuple[str, ...]:
    """Match selected words and phrases without treating every suffix as negation."""
    value = lowercase_az(text)
    matches = list(_WORD.finditer(value))
    result = []
    i = 0
    while i < len(matches):
        current = matches[i]
        word = current.group()
        if word == "heç" and i + 1 < len(matches):
            following = matches[i + 1]
            gap = value[current.end():following.start()]
            if gap.isspace() and following.group() in {"bir", "kim", "nə", "vaxt"}:
                result.append("heç " + following.group())
                i += 2
                continue
        if word in _PARTICLES or word in _VERBS or word == "heç":
            result.append(word)
        i += 1
    return tuple(result)


def analyze_signals(text: str, *, html: bool = False, urls: bool = True) -> TextSignals:
    """Preserve model input. Return cues separately without assigning polarity."""
    cleaned = clean_text(text, html=html, urls=urls)
    return TextSignals(cleaned, extract_emojis(cleaned), negation_cues(cleaned))

