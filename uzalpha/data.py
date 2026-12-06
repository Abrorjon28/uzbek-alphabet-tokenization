"""Experiment presets and text loading.

Books (training + in-domain test): tahrirchi/uz-books-v2, split "lat".
News (out-of-domain test):         tahrirchi/uz-crawl,    split "news".

Both datasets are streamed, so only the requested amount of text is
downloaded. The in-domain test set is taken from the *next* books in the same
stream after the training budget is used up, so no book is in both sets.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Iterable, Iterator

MAX_LINE_CHARS = 2000  # SentencePiece rejects very long lines (max_sentence_length)
MIN_LINE_CHARS = 20

BOOKS = ("tahrirchi/uz-books-v2", "lat")
NEWS = ("tahrirchi/uz-crawl", "news")

# chars: (train, in-domain test, out-of-domain test)
# vocab: family -> vocabulary sizes to train
PRESETS = {
    "full": {
        "chars": (60_000_000, 3_000_000, 3_000_000),
        "vocab": {
            "spm": [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
            "spm_noscript": [4096, 16384, 65536],
            "bytelevel": [4096, 16384, 65536],
        },
    },
    "quick": {
        "chars": (15_000_000, 1_000_000, 1_000_000),
        "vocab": {
            "spm": [1024, 4096, 16384],
            "spm_noscript": [4096, 16384],
            "bytelevel": [4096, 16384],
        },
    },
    # Offline check of the whole pipeline on a small local file (--local-file).
    # The file is split 80/10/10 into train/test/ood; char budgets are unlimited.
    "smoke": {
        "chars": (10**12, 10**12, 10**12),
        "vocab": {
            "spm": [400, 800],
            "spm_noscript": [400],
            "bytelevel": [600],
        },
    },
}


def chunk_lines(text: str) -> Iterator[str]:
    """Split a document into clean lines of 20..2000 characters (cut at spaces)."""
    for line in text.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        while len(line) > MAX_LINE_CHARS:
            cut = line.rfind(" ", 0, MAX_LINE_CHARS)
            cut = cut if cut > 0 else MAX_LINE_CHARS
            yield line[:cut]
            line = line[cut:].strip()
        if len(line) >= MIN_LINE_CHARS:
            yield line


def take_chars(docs: Iterable[str], budget: int) -> list[str]:
    """Take lines from ``docs`` until ``budget`` characters are collected.

    Stops in the middle of a document. When ``docs`` is a shared generator,
    the next call therefore starts at the *next* document, so two consecutive
    calls never share a document.
    """
    out, used = [], 0
    for doc in docs:
        for line in chunk_lines(doc):
            out.append(line)
            used += len(line)
            if used >= budget:
                return out
    return out


def stream_hf(name: str, split: str) -> Iterator[str]:
    from datasets import load_dataset

    for row in load_dataset(name, split=split, streaming=True):
        text = row.get("text")
        if text:
            yield text


def load_samples(
    train_chars: int,
    test_chars: int,
    ood_chars: int,
    local_file: str | None = None,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Return {"train", "test", "ood"} lists of lines.

    With ``local_file`` (documents separated by blank lines) everything runs
    offline: documents are shuffled and split 80/10/10.
    """
    if local_file:
        text = Path(local_file).read_text(encoding="utf-8")
        docs = [d for d in re.split(r"\n\s*\n", text) if d.strip()]
        if len(docs) < 10:
            raise ValueError(f"{local_file}: need at least 10 blank-line-separated documents, got {len(docs)}")
        random.Random(seed).shuffle(docs)
        a, b = int(len(docs) * 0.8), int(len(docs) * 0.9)
        return {
            "train": take_chars(docs[:a], train_chars),
            "test": take_chars(docs[a:b], test_chars),
            "ood": take_chars(docs[b:], ood_chars),
        }

    books = stream_hf(*BOOKS)
    train = take_chars(books, train_chars)
    test = take_chars(books, test_chars)  # continues the stream: unseen books
    ood = take_chars(stream_hf(*NEWS), ood_chars)
    return {"train": train, "test": test, "ood": ood}


def count_words(lines: list[str]) -> int:
    """Whitespace-separated words."""
    return sum(len(line.split()) for line in lines)
