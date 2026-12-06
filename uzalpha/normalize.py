"""Text normalization and alphabet conversion for Uzbek Latin.

Four text conditions are compared in this project:

* ``old``            - current (1995) Latin alphabet: Oʻ, Gʻ, Sh, Ch, written
                       with the official ʻ (U+02BB MODIFIER LETTER TURNED COMMA).
* ``old_apostrophe`` - the same text, but Oʻ/Gʻ typed with a plain ' (U+0027),
                       the way most people actually write on a keyboard.
* ``og_only``        - only Oʻ/Gʻ replaced with Ö/Ğ; Sh/Ch kept as two letters.
* ``new``            - the 2026 reform: Oʻ->Ö, Gʻ->Ğ, Sh->Ş, Ch->Ç.

Real corpora mix ʻ, ', ‘, ’, ` and ʼ. Before any conversion, such a mark is
mapped to ʻ **only when it directly follows O/o/G/g**. Marks after other
letters (the glottal stop in ``taʼlim``, ``maʼno``, ``sanʼat``) and the
separator in ``s'h`` (``Is'hoq``) are left exactly as they are.
"""

from __future__ import annotations

import re

TURNED_COMMA = "ʻ"  # ʻ  the official mark in Oʻ and Gʻ

# Characters people actually type in place of ʻ (used by the production-tokenizer test)
APOSTROPHE_VARIANTS = {
    "turned_comma": "ʻ",  # ʻ  correct
    "apostrophe": "'",         # '  ASCII apostrophe (most common on keyboards)
    "left_quote": "‘",    # ‘  left single quotation mark (phone/Word autocorrect)
    "backtick": "`",           # `  grave accent
}

# Every mark accepted as "the ʻ of Oʻ/Gʻ" in input text
_MARKS = "ʻ'‘’`ʼ"  # ʻ ' ‘ ’ ` ʼ
_OG_ANY_MARK = re.compile(f"([OoGg])[{re.escape(_MARKS)}]")
_OG_TURNED = re.compile(f"([OoGg]){TURNED_COMMA}")

_NEW_OG = {"O": "Ö", "o": "ö", "G": "Ğ", "g": "ğ"}
# Upper-case digraph first so that "SH" (all caps) becomes "Ş", not "ŞH"
_NEW_SHCH = [
    ("SH", "Ş"), ("Sh", "Ş"), ("sh", "ş"),
    ("CH", "Ç"), ("Ch", "Ç"), ("ch", "ç"),
]

CONDITIONS = ("old", "old_apostrophe", "og_only", "new")


def normalize_og(text: str) -> str:
    """Map any apostrophe-like mark directly after O/o/G/g to ʻ (U+02BB)."""
    return _OG_ANY_MARK.sub(lambda m: m.group(1) + TURNED_COMMA, text)


def _set_og_mark(text: str, mark: str) -> str:
    """Replace the ʻ of Oʻ/Gʻ (and only that ʻ) in normalized text with ``mark``."""
    return _OG_TURNED.sub(lambda m: m.group(1) + mark, text)


def with_variant(text: str, variant: str) -> str:
    """Write Oʻ/Gʻ with one of APOSTROPHE_VARIANTS, whatever the input style."""
    return _set_og_mark(normalize_og(text), APOSTROPHE_VARIANTS[variant])


def to_condition(text: str, condition: str) -> str:
    """Return ``text`` (any apostrophe style) in the requested condition."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition!r}; expected one of {CONDITIONS}")
    text = normalize_og(text)
    if condition == "old":
        return text
    if condition == "old_apostrophe":
        return _set_og_mark(text, "'")
    text = _OG_TURNED.sub(lambda m: _NEW_OG[m.group(1)], text)
    if condition == "og_only":
        return text
    for a, b in _NEW_SHCH:  # condition == "new"
        text = text.replace(a, b)
    return text
