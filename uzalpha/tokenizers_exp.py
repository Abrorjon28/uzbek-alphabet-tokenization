"""Train BPE tokenizers from scratch and count tokens.

Three tokenizer families:

* ``spm``          - SentencePiece BPE with default settings. Its default
                     ``split_by_unicode_script=True`` puts a boundary between
                     characters of different Unicode scripts. ʻ (U+02BB) has
                     script "Common", so Oʻ can never become one token and
                     Oʻzbekiston is split as O | ʻ | zbekiston.
* ``spm_noscript`` - the same, with ``split_by_unicode_script=False``.
* ``bytelevel``    - GPT-2 style byte-level BPE (Hugging Face ``tokenizers``):
                     the GPT-2 regex pre-tokenizer, then BPE over UTF-8 bytes.
                     This is the design family of GPT-4o, Llama 3 and Qwen.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

FAMILIES = ("spm", "spm_noscript", "bytelevel")

SPM_SETTINGS = dict(
    model_type="bpe",
    character_coverage=0.9999,
    hard_vocab_limit=False,  # small corpora may not support the requested size
    input_sentence_size=2_000_000,
    shuffle_input_sentence=True,
)


@dataclass
class Trained:
    family: str
    vocab_size: int  # requested
    obj: object

    @property
    def actual_vocab_size(self) -> int:
        if self.family.startswith("spm"):
            return self.obj.get_piece_size()
        return self.obj.get_vocab_size()

    def count_tokens(self, lines: list[str]) -> int:
        if self.family.startswith("spm"):
            return sum(len(ids) for ids in self.obj.encode(lines))
        return sum(len(e.ids) for e in self.obj.encode_batch(lines))

    def pieces(self, text: str) -> list[str]:
        if self.family.startswith("spm"):
            return self.obj.encode(text, out_type=str)
        enc = self.obj.encode(text)
        # byte-level tokens are unreadable bytes; show the text span each one covers
        return [text[s:e] for s, e in enc.offsets]


def train(corpus: str | Path, family: str, vocab_size: int, workdir: str | Path) -> Trained:
    """Train one tokenizer on ``corpus`` (one line per sentence, UTF-8)."""
    corpus, workdir = str(corpus), Path(workdir)
    if family in ("spm", "spm_noscript"):
        import sentencepiece as spm

        prefix = str(workdir / f"{family}_{vocab_size}")
        spm.SentencePieceTrainer.train(
            input=corpus,
            model_prefix=prefix,
            vocab_size=vocab_size,
            split_by_unicode_script=(family == "spm"),
            num_threads=os.cpu_count() or 2,
            minloglevel=2,
            **SPM_SETTINGS,
        )
        return Trained(family, vocab_size, spm.SentencePieceProcessor(model_file=prefix + ".model"))

    if family == "bytelevel":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # GPT-2 regex
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train([corpus], trainer=trainer)
        return Trained(family, vocab_size, tok)

    raise ValueError(f"unknown family: {family!r}; expected one of {FAMILIES}")
