import pytest

from uzalpha.data import MAX_LINE_CHARS, MIN_LINE_CHARS, chunk_lines
from uzalpha.normalize import (
    APOSTROPHE_VARIANTS,
    CONDITIONS,
    TURNED_COMMA,
    normalize_og,
    to_condition,
    with_variant,
)

# every mark people type in place of ʻ: ʻ ' ‘ ’ ` ʼ
INPUT_MARKS = ["ʻ", "'", "‘", "’", "`", "ʼ"]

SENTENCE = "Oʻzbekiston Respublikasi toʻgʻrisida qonun. Shahar choy ichdi."


# --- old -> new conversion ------------------------------------------------------

def test_old_to_new_basic():
    assert to_condition("Oʻzbekiston", "new") == "Özbekiston"
    assert to_condition("toʻgʻri", "new") == "töğri"
    assert to_condition("shahar", "new") == "şahar"
    assert to_condition("choy", "new") == "çoy"
    assert to_condition("bogʻ togʻ", "new") == "boğ toğ"  # word-final gʻ


def test_old_to_new_sentence():
    assert to_condition(SENTENCE, "new") == "Özbekiston Respublikasi töğrisida qonun. Şahar çoy içdi."


# --- upper / lower / title case ----------------------------------------------------

@pytest.mark.parametrize("old, new", [
    ("OʻZBEKISTON", "ÖZBEKISTON"),
    ("GʻALABA", "ĞALABA"),
    ("Gʻalaba", "Ğalaba"),
    ("SHAHAR", "ŞAHAR"),
    ("Shahar", "Şahar"),
    ("shahar", "şahar"),
    ("CHOY", "ÇOY"),
    ("Choy", "Çoy"),
    ("choy", "çoy"),
    ("TOSHKENT", "TOŞKENT"),
    ("Toshkent", "Toşkent"),
    ("oʻqituvchi", "öqituvçi"),
])
def test_case_handling(old, new):
    assert to_condition(old, "new") == new


# --- apostrophe variants -----------------------------------------------------------

@pytest.mark.parametrize("mark", INPUT_MARKS)
def test_every_input_mark_is_normalized(mark):
    for o in "OoGg":
        assert normalize_og(f"{o}{mark}x") == f"{o}{TURNED_COMMA}x"
    assert to_condition(f"O{mark}zbekiston to{mark}g{mark}ri", "new") == "Özbekiston töğri"
    assert to_condition(f"O{mark}zbekiston", "old") == "Oʻzbekiston"
    assert to_condition(f"O{mark}zbekiston", "old_apostrophe") == "O'zbekiston"


def test_mixed_marks_in_one_text():
    mixed = "O'zbekiston to‘g’risida o`qituvchi gʼoya Oʻzbek"
    assert to_condition(mixed, "old") == "Oʻzbekiston toʻgʻrisida oʻqituvchi gʻoya Oʻzbek"
    assert to_condition(mixed, "old_apostrophe") == "O'zbekiston to'g'risida o'qituvchi g'oya O'zbek"
    assert to_condition(mixed, "og_only") == "Özbekiston töğrisida öqituvchi ğoya Özbek"
    assert to_condition(mixed, "new") == "Özbekiston töğrisida öqituvçi ğoya Özbek"


@pytest.mark.parametrize("variant, mark", APOSTROPHE_VARIANTS.items())
def test_with_variant_from_any_style(variant, mark):
    for src in ["Oʻzbek toʻgʻri", "O'zbek to'g'ri", "O‘zbek to’g`ri"]:
        assert with_variant(src, variant) == f"O{mark}zbek to{mark}g{mark}ri"


# --- the glottal stop (tutuq belgisi) after other letters is never touched ------------

@pytest.mark.parametrize("word", ["ta’lim", "taʼlim", "ta'lim", "maʼno", "sanʼat", "e’lon", "mas'ul"])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_glottal_stop_preserved(word, condition):
    assert to_condition(word, condition) == word


@pytest.mark.parametrize("variant", APOSTROPHE_VARIANTS)
def test_glottal_stop_preserved_by_with_variant(variant):
    assert with_variant("ta’lim maʼno", variant) == "ta’lim maʼno"


def test_glottal_stop_next_to_og_in_one_text():
    s = "Oʻzbekiston taʼlim toʻgʻrisida ta’lim"
    assert to_condition(s, "old_apostrophe") == "O'zbekiston taʼlim to'g'risida ta’lim"
    assert to_condition(s, "new") == "Özbekiston taʼlim töğrisida ta’lim"


def test_s_h_separator_not_converted():
    # s'h separates s and h (Is'hoq); it is not the digraph sh
    assert to_condition("Is'hoq", "new") == "Is'hoq"
    assert to_condition("Isʼhoq", "new") == "Isʼhoq"


# --- all conditions ----------------------------------------------------------------------

def test_all_conditions():
    s = "Oʻzbekiston toʻgʻrisida shahar choy SHAHAR"
    expected = {
        "old": s,
        "old_apostrophe": "O'zbekiston to'g'risida shahar choy SHAHAR",
        "og_only": "Özbekiston töğrisida shahar choy SHAHAR",
        "new": "Özbekiston töğrisida şahar çoy ŞAHAR",
    }
    assert set(expected) == set(CONDITIONS)
    for cond, out in expected.items():
        assert to_condition(s, cond) == out


@pytest.mark.parametrize("condition", CONDITIONS)
def test_conditions_are_idempotent(condition):
    once = to_condition(SENTENCE, condition)
    assert to_condition(once, condition) == once


def test_text_without_uzbek_specials_is_unchanged():
    s = "Kitob 2027-yil 22-aprel kuni kitob bosildi."
    for cond in CONDITIONS:
        assert to_condition(s, cond) == s


def test_new_has_no_digraphs_or_marks_left():
    out = to_condition(SENTENCE, "new")
    assert TURNED_COMMA not in out
    assert "sh" not in out.lower() and "ch" not in out.lower()


def test_unknown_condition_raises():
    with pytest.raises(ValueError):
        to_condition("Oʻzbek", "cyrillic")


# --- line chunking used for the corpora -------------------------------------------------

def test_chunk_lines_limits():
    long_text = " ".join(["soʻz"] * 2000)  # ~10k chars on one line
    lines = list(chunk_lines(long_text + "\nqisqa\n"))
    assert len(lines) > 1
    assert all(MIN_LINE_CHARS <= len(l) <= MAX_LINE_CHARS for l in lines)
    assert " ".join(lines) == long_text  # split only at spaces, nothing lost
