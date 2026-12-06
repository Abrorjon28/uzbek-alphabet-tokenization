"""How production LLM tokenizers handle the ways people type Oʻ, and the new alphabet.

Each tokenizer is loaded inside try/except: if one is unavailable (gated,
offline, renamed, missing package), it is skipped and the rest still run.
Hugging Face tokenizers only need the tokenizer files, not the model weights.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from .normalize import APOSTROPHE_VARIANTS, to_condition, with_variant

TIKTOKEN_ENCODINGS = {
    "GPT-4o (o200k_base)": "o200k_base",
    "GPT-4 (cl100k_base)": "cl100k_base",
}
HF_MODELS = {
    "Llama 3.1": "NousResearch/Meta-Llama-3.1-8B",
    "Qwen 2.5": "Qwen/Qwen2.5-7B",
    "Gemma 2": "unsloth/gemma-2-2b",
    "mT5": "google/mt5-small",
    "BLOOM": "bigscience/bloom-560m",
}

Encoder = Callable[[list[str]], list[list[int]]]   # batch of texts -> token ids
Pieces = Callable[[str], list[str]]                # one text -> token strings


@lru_cache(maxsize=1)
def load_all() -> dict[str, tuple[Encoder, Pieces]]:
    loaded: dict[str, tuple[Encoder, Pieces]] = {}
    try:
        import tiktoken

        for name, enc_name in TIKTOKEN_ENCODINGS.items():
            try:
                enc = tiktoken.get_encoding(enc_name)
                loaded[name] = (
                    lambda ts, enc=enc: enc.encode_ordinary_batch(ts),
                    lambda t, enc=enc: [enc.decode_single_token_bytes(i).decode("utf-8", "backslashreplace")
                                        for i in enc.encode_ordinary(t)],
                )
            except Exception as e:  # noqa: BLE001
                print(f"skip {name}: {type(e).__name__}: {e}")
    except ImportError:
        print("tiktoken not installed: skipping GPT tokenizers")

    try:
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        for name, repo in HF_MODELS.items():
            try:
                tok = AutoTokenizer.from_pretrained(repo)
                loaded[name] = (
                    lambda ts, tok=tok: tok(ts, add_special_tokens=False)["input_ids"],
                    lambda t, tok=tok: [tok.decode([i]) for i in tok.encode(t, add_special_tokens=False)],
                )
            except Exception as e:  # noqa: BLE001
                print(f"skip {name} ({repo}): {type(e).__name__}: {str(e)[:200]}")
    except ImportError:
        print("transformers not installed: skipping Hugging Face tokenizers")
    print(f"production tokenizers loaded: {', '.join(loaded) or 'none'}")
    return loaded


def spellings(text: str) -> dict[str, str]:
    """The same text in the four ways of typing Oʻ/Gʻ, plus the new alphabet."""
    forms = {v: with_variant(text, v) for v in APOSTROPHE_VARIANTS}
    forms["new_alphabet"] = to_condition(text, "new")
    return forms


def spelling_table(word: str = "Oʻzbekiston"):
    """Token pieces for one word written five ways, for every tokenizer."""
    import pandas as pd

    rows = []
    for tok_name, (_, pieces) in load_all().items():
        for form_name, form in spellings(word).items():
            p = pieces(form)
            rows.append({"tokenizer": tok_name, "spelling": form_name, "text": form,
                         "n_tokens": len(p), "pieces": " | ".join(p)})
    return pd.DataFrame(rows)


def corpus_table(lines: list[str]):
    """Tokens on the same lines in each spelling, for every tokenizer.

    vs_correct_pct = % more (+) or fewer (-) tokens than the correct ʻ spelling.
    Words are counted once, on the correct old-alphabet text.
    """
    import pandas as pd

    old = [with_variant(l, "turned_comma") for l in lines]
    n_words = sum(len(l.split()) for l in old)
    forms = [spellings(l) for l in lines]
    rows = []
    for tok_name, (encode, _) in load_all().items():
        for form_name in forms[0] if forms else []:
            n_tok = sum(len(ids) for ids in encode([f[form_name] for f in forms]))
            rows.append({"tokenizer": tok_name, "spelling": form_name, "tokens": n_tok,
                         "words": n_words, "fertility": round(n_tok / n_words, 4)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base = df[df.spelling == "turned_comma"].set_index("tokenizer")["tokens"]
    df["vs_correct_pct"] = (100 * (df["tokens"] / df["tokenizer"].map(base) - 1)).round(3)
    return df
