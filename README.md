# Does the new Uzbek alphabet make tokenization cheaper?

## Overview

Uzbekistan adopted a revised Latin alphabet on **21 October 2026**. It takes effect on **22 April 2027**. It changes four letters:

| Old | New |
|---|---|
| Oʻ oʻ | Ö ö |
| Gʻ gʻ | Ğ ğ |
| Sh sh | Ş ş |
| Ch ch | Ç ç |

Language models do not read letters. They read **tokens**, pieces of text taken from a fixed vocabulary. The number of tokens decides how much text fits into a model's context, how much an API call costs and how long processing takes. This repository measures how many tokens Uzbek text needs in the old and the new alphabet. It also asks why the difference exists.

> **Credit.** This project started as a replication of an analysis by **Kilichbek** ([@kilich_bek_blog](https://t.me/equilibrium424/673)). That analysis trained BPE tokenizers on Uzbek books in both alphabets and found that the new alphabet needs about **14% fewer tokens**, almost entirely because of Ö and Ğ. This repository rebuilds that setup from the published description and extends it with the questions below. Any mistakes in the replication are mine.

## Background and motivation

The official old-alphabet letters Oʻ and Gʻ are written with a separate mark, the turned comma ʻ (U+02BB). Two facts make this mark expensive for tokenizers:

1. **Unicode script.** ʻ belongs to the Unicode script *Common*, not *Latin*. SentencePiece splits text at script boundaries by default (`split_by_unicode_script=True`), so it can never merge ʻ with the letter before it. `Oʻzbekiston` is always cut into at least `O | ʻ | zbekiston`, however large the vocabulary is.
2. **What people type.** Standard keyboards have no key for ʻ, so most people type `'` (U+0027), `‘` (U+2018) or `` ` `` instead. The same word therefore appears in several byte forms, and each one is tokenized differently.

The new letters Ö and Ğ are single Latin characters, so both problems disappear. Ş and Ç replace two-letter digraphs with one letter. The question is how much of the reported saving comes from the alphabet itself and how much comes from the way a particular tokenizer treats ʻ.

## Research questions

- **RQ1 (replication).** Does the new alphabet save tokens, and how many? Does the ~14% saving hold up when the experiment is rerun independently?
- **RQ2 (tokenizer design).** How much does the result depend on tokenizer design? Does the saving survive with script splitting turned off, and with GPT-style byte-level BPE?
- **RQ3 (production tokenizers).** How do existing LLM tokenizers handle the different ways of typing Oʻ, and the new alphabet?

## Method

### Text conditions

The same text is converted into each condition by [uzalpha/normalize.py](uzalpha/normalize.py):

| Condition | Oʻ/Gʻ written as | Sh/Ch written as | Used by |
|---|---|---|---|
| `old` | O + ʻ (U+02BB, official) | Sh, Ch | all families |
| `old_apostrophe` | O + ' (U+0027, what most people type) | Sh, Ch | all families |
| `og_only` | Ö, Ğ | Sh, Ch | `spm` only |
| `new` | Ö, Ğ | Ş, Ç | all families |

`og_only` separates the effect of Ö/Ğ from the effect of Ş/Ç.

Conversion rules:

- Upper case and lower case are handled (`OʻZBEKISTON → ÖZBEKISTON`, `Shahar → Şahar`, `SHAHAR → ŞAHAR`).
- Before conversion, every apostrophe-like mark (ʻ ' ‘ ’ ` ʼ) **directly after O, o, G or g** is normalized to ʻ, because the source data mixes several characters.
- Apostrophes anywhere else are left alone. That includes the glottal stop in words like `ta’lim`, `maʼno` and `san'at`.
- `Is'hoq` stays unchanged: the apostrophe separates s and h, so it is not the digraph Sh.

### Tokenizer families (RQ1, RQ2)

A fresh tokenizer is trained for every family, condition and vocabulary size, always on the same text converted into that condition.

| Family | What it is | Why it is included |
|---|---|---|
| `spm` | SentencePiece BPE with default settings | the replication of the original analysis |
| `spm_noscript` | SentencePiece BPE with `split_by_unicode_script=False` | lets ʻ merge with the letter before it, to test whether the saving is a script-splitting artifact |
| `bytelevel` | Hugging Face `tokenizers` byte-level BPE with the GPT-2 pre-tokenizer regex | the family behind GPT-4o, Llama 3 and Qwen |

SentencePiece settings: `model_type=bpe`, `character_coverage=0.9999`, `hard_vocab_limit=False`, `input_sentence_size=2,000,000`, `shuffle_input_sentence=True`. Because `hard_vocab_limit` is off, a small corpus can yield fewer pieces than requested. The actual vocabulary size of every tokenizer is recorded in `summary.json`.

### Production tokenizers (RQ3)

| Name | Source |
|---|---|
| GPT-4o | `tiktoken` `o200k_base` |
| GPT-4 | `tiktoken` `cl100k_base` |
| Llama 3.1 | `NousResearch/Meta-Llama-3.1-8B` |
| Qwen 2.5 | `Qwen/Qwen2.5-7B` |
| Gemma 2 | `unsloth/gemma-2-2b` |
| mT5 | `google/mt5-small` |
| BLOOM | `bigscience/bloom-560m` |

Only the tokenizer files are downloaded, not the model weights. Each tokenizer is loaded inside `try/except`, so one that cannot be loaded is skipped and logged, and the run continues. The same in-domain test lines (at most 3,000) are tokenized in five spellings: the four ways of typing Oʻ/Gʻ (ʻ ' ‘ `) and the new alphabet.

### Data

| Role | Dataset |
|---|---|
| Training | [tahrirchi/uz-books-v2](https://huggingface.co/datasets/tahrirchi/uz-books-v2), split `lat`, column `text` |
| In-domain test | the books that come next in the same stream, with no overlap with training books |
| Out-of-domain test | [tahrirchi/uz-crawl](https://huggingface.co/datasets/tahrirchi/uz-crawl), split `news` |

Datasets are streamed, so nothing is downloaded in full. Documents are cut into lines of at most 2,000 characters, broken at spaces. Lines shorter than 20 characters are dropped. Each split is filled up to its character budget.

### Metrics

- **Fertility** = tokens ÷ whitespace-separated words. Words are always counted on the `old` text, so every condition is divided by the same number and the values are directly comparable.
- **Saving** = percentage of fewer tokens than the `old` condition, for the same family, vocabulary size and test split. A positive value means the condition needs fewer tokens.
- For production tokenizers, the baseline is the correct ʻ spelling. A positive value means more tokens than with ʻ.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/Abrorjon2009/uzbek-alphabet-tokenization.git
cd uzbek-alphabet-tokenization
pip install -r requirements.txt
python -m pytest -q tests
```

The easiest way to run the full experiment is Google Colab: open [notebooks/run_in_colab.ipynb](notebooks/run_in_colab.ipynb) and run all cells.

## Presets

| Preset | Train / in-domain test / out-of-domain test (characters) | `spm` vocab sizes | `spm_noscript` and `bytelevel` vocab sizes | Data source |
|---|---|---|---|---|
| `full` | 60M / 3M / 3M | 1024, 2048, …, 131072 (powers of 2) | 4096, 16384, 65536 | Hugging Face |
| `quick` | 15M / 1M / 1M | 1024, 4096, 16384 | 4096, 16384 | Hugging Face |
| `smoke` | a local file, split 80/10/10 by document | 400, 800 | 400 (`spm_noscript`), 600 (`bytelevel`) | `--local-file` |

`smoke` only checks that the pipeline works. Its numbers mean nothing. The included [sample.txt](sample.txt) is **synthetic** Uzbek text generated for this purpose.

## Commands

```bash
python run_experiment.py --preset full                     # the real experiment (Colab recommended)
python run_experiment.py --preset quick                    # smaller version of the same
python run_experiment.py --preset smoke --local-file sample.txt --skip-real   # offline pipeline check
```

| Option | Meaning |
|---|---|
| `--preset {full,quick,smoke}` | size of the run (default `quick`) |
| `--local-file PATH` | use a local text file instead of Hugging Face; documents are separated by blank lines (required for `smoke`) |
| `--skip-real` | skip the production tokenizers (RQ3) |
| `--out DIR` | folder that receives `results/` and `figures/` (default: the repository root) |

## Outputs

`results/`

| File | Contents |
|---|---|
| `sweep.csv` | one row per family × vocabulary size × condition × split: `tokens`, `words`, `fertility` |
| `pieces_<condition>.txt` | how the largest `spm` tokenizer splits `Oʻzbekiston Respublikasi toʻgʻrisida qonun` in that condition |
| `real_spellings.csv` | production tokenizers: the pieces of `Oʻzbekiston` in each of the five spellings |
| `real_corpus.csv` | production tokenizers: tokens, fertility and `vs_correct_pct` on the test lines in each spelling |
| `summary.json` | savings vs `old` for every family/split/condition/vocab size, production results, and the full `config` (preset, data sizes, requested and actual vocab sizes, SentencePiece settings, package versions, runtime) |

`figures/`

| File | Contents |
|---|---|
| `fertility_<family>_<split>.png` | fertility against vocabulary size (log₂ axis), one line per condition |
| `savings.png` | % fewer tokens than `old`, one panel per family × test split |
| `real_tokenizers.png` | production tokenizers: % tokens relative to the correct ʻ spelling |

`real_*.csv` and `real_tokenizers.png` are not written with `--skip-real`. Trained tokenizer models are temporary and are not kept.

## Results

*To be filled in after the full run.*

## Limitations

1. **Small corpora.** The tokenizers are trained on tens of millions of characters, not on web-scale data. Absolute fertility values will differ from those of production tokenizers. The comparison between alphabets is the point, not the absolute numbers.
2. **Naive Sh/Ch replacement.** `sh → ş` and `ch → ç` are replaced everywhere, including inside foreign words and names (for example English names in news text), where real writers would keep the digraph. This slightly overstates the effect of Ş/Ç.
3. **Fewer tokens ≠ better understanding.** Fewer tokens means cheaper and faster processing and more text per context window. It does not by itself mean that a model understands Uzbek better. That would require training and evaluating models.
4. **Noisy source text.** The books corpus comes from OCR and contains recognition errors. Both corpora spell Oʻ/Gʻ inconsistently. Normalization fixes the marks after O/G, but not other errors.
5. **Production results depend on the tokenizer.** How a production tokenizer handles each spelling depends on its vocabulary, its pre-tokenization rules and its normalization (for example NFKC in some SentencePiece models). The results describe these specific tokenizer versions and may not generalize to others.

## Repository layout

```
run_experiment.py          command-line entry point: data → training → counting → figures → summary
uzalpha/normalize.py       old/new alphabet conversion and apostrophe normalization
uzalpha/data.py            presets, dataset streaming, line chunking, local-file loading
uzalpha/tokenizers_exp.py  training the three tokenizer families behind one interface
uzalpha/real_tokenizers.py loading and measuring production tokenizers
uzalpha/plots.py           all figures
tests/test_normalize.py    tests for the conversion rules and line chunking
notebooks/run_in_colab.ipynb   one-click Colab run
sample.txt                 synthetic Uzbek text for the smoke preset
```

## License

Code: MIT (see [LICENSE](LICENSE)). The datasets belong to their owners: uz-books-v2 and uz-crawl, both by [Tahrirchi](https://huggingface.co/tahrirchi).

## Author

**Abrorjon Qodiraliyev**, Namangan Presidential School, Uzbekistan.

Original analysis and idea: **Kilichbek** ([@kilich_bek_blog](https://t.me/equilibrium424/673)).
