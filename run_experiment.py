"""Run the experiment and write results/ and figures/.

    python run_experiment.py --preset full                    # ~60M chars, Colab
    python run_experiment.py --preset quick                   # ~15M chars
    python run_experiment.py --preset smoke --local-file sample.txt --skip-real   # offline check

See README.md for what each output contains.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from uzalpha import plots
from uzalpha.data import BOOKS, MAX_LINE_CHARS, MIN_LINE_CHARS, NEWS, PRESETS, count_words, load_samples
from uzalpha.normalize import CONDITIONS, to_condition
from uzalpha.tokenizers_exp import SPM_SETTINGS, train

EXAMPLE = "Oʻzbekiston Respublikasi toʻgʻrisida qonun"
REAL_CORPUS_LINES = 3000
EVAL_SPLITS = ("test", "ood")


def conditions_for(family: str) -> tuple[str, ...]:
    return CONDITIONS if family == "spm" else ("old", "old_apostrophe", "new")


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("sentencepiece", "tokenizers", "datasets", "tiktoken", "transformers"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def savings_table(df: pd.DataFrame) -> dict:
    """family -> split -> condition -> {vocab_size: % fewer tokens than old}."""
    out: dict = {}
    for (family, split), d in df.groupby(["family", "split"]):
        piv = d.pivot_table(index="vocab_size", columns="condition", values="tokens")
        for cond in piv.columns.drop("old"):
            pct = (100 * (1 - piv[cond] / piv["old"])).round(2)
            out.setdefault(family, {}).setdefault(split, {})[cond] = {int(v): float(p) for v, p in pct.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--local-file", default=None, help="offline text file (documents separated by blank lines)")
    ap.add_argument("--skip-real", action="store_true", help="skip the production LLM tokenizers")
    ap.add_argument("--out", default=".", help="folder that receives results/ and figures/")
    args = ap.parse_args()
    if args.preset == "smoke" and not args.local_file:
        ap.error("--preset smoke runs offline and needs --local-file (e.g. sample.txt)")

    preset = PRESETS[args.preset]
    res_dir, fig_dir = Path(args.out) / "results", Path(args.out) / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    # 1. data -----------------------------------------------------------------
    data = load_samples(*preset["chars"], local_file=args.local_file)
    data_stats = {s: {"lines": len(v), "chars": sum(map(len, v)), "words": count_words(v)} for s, v in data.items()}
    for s, st in data_stats.items():
        log(f"{s:5s}: {st['lines']:,} lines, {st['chars']:,} chars, {st['words']:,} words")
    if not all(data[s] for s in ("train", *EVAL_SPLITS)):
        raise SystemExit("a data split is empty: use a larger --local-file")
    words = {s: data_stats[s]["words"] for s in EVAL_SPLITS}  # always counted on the old text

    # the same evaluation text in every condition
    eval_texts = {s: {c: [to_condition(l, c) for l in data[s]] for c in CONDITIONS} for s in EVAL_SPLITS}

    # 2. train and count -------------------------------------------------------
    rows, actual_vocab, pieces = [], {}, {}
    with tempfile.TemporaryDirectory(prefix="uzalpha_") as tmp:
        for cond in CONDITIONS:
            families = [f for f in preset["vocab"] if cond in conditions_for(f)]
            if not families:
                continue
            corpus = Path(tmp) / f"train_{cond}.txt"
            corpus.write_text("\n".join(to_condition(l, cond) for l in data["train"]), encoding="utf-8")
            for family in families:
                sizes = preset["vocab"][family]
                for size in sizes:
                    tok = train(corpus, family, size, workdir=tmp)
                    actual_vocab.setdefault(family, {}).setdefault(cond, {})[size] = tok.actual_vocab_size
                    for split in EVAL_SPLITS:
                        n = tok.count_tokens(eval_texts[split][cond])
                        rows.append({"family": family, "vocab_size": size, "condition": cond, "split": split,
                                     "tokens": n, "words": words[split], "fertility": round(n / words[split], 4)})
                    if family == "spm" and size == max(sizes):
                        p = " | ".join(tok.pieces(to_condition(EXAMPLE, cond)))
                        pieces[cond] = p
                        (res_dir / f"pieces_{cond}.txt").write_text(p + "\n", encoding="utf-8")
                    log(f"{family:12s} vocab {size:>6d} (actual {tok.actual_vocab_size:>6d})  {cond}")
                    for f in Path(tmp).glob(f"{family}_{size}.*"):
                        f.unlink()  # model files are not kept
            corpus.unlink()

    order = {c: i for i, c in enumerate(CONDITIONS)}
    df = pd.DataFrame(rows).sort_values(
        ["family", "split", "vocab_size", "condition"], key=lambda s: s.map(order) if s.name == "condition" else s)
    df.to_csv(res_dir / "sweep.csv", index=False)

    # 3. figures ----------------------------------------------------------------
    for family in df.family.unique():
        for split in EVAL_SPLITS:
            plots.plot_fertility(df, family, split, fig_dir / f"fertility_{family}_{split}.png")
    plots.plot_savings(df, fig_dir / "savings.png")

    # 4. production tokenizers ----------------------------------------------------
    summary: dict = {"savings_pct_vs_old": savings_table(df), "pieces_largest_spm": pieces}
    if not args.skip_real:
        from uzalpha import real_tokenizers as rt

        sp = rt.spelling_table()
        sp.to_csv(res_dir / "real_spellings.csv", index=False)
        rc = rt.corpus_table(data["test"][:REAL_CORPUS_LINES])
        rc.to_csv(res_dir / "real_corpus.csv", index=False)
        plots.plot_real(rc, fig_dir / "real_tokenizers.png")
        if not rc.empty:
            summary["real_tokenizers_pct_vs_correct"] = (
                rc.pivot_table(index="tokenizer", columns="spelling", values="vs_correct_pct").round(2).to_dict())
            summary["real_tokenizers_loaded"] = list(dict.fromkeys(rc.tokenizer))
        if not sp.empty:
            summary["real_spellings_n_tokens"] = sp.pivot_table(
                index="tokenizer", columns="spelling", values="n_tokens").astype(int).to_dict()

    # 5. summary ----------------------------------------------------------------
    summary["config"] = {
        "preset": args.preset,
        "local_file": args.local_file,
        "datasets": None if args.local_file else {"books": "/".join(BOOKS), "news_ood": "/".join(NEWS)},
        "char_budget": dict(zip(("train", "test", "ood"), preset["chars"])),
        "data": data_stats,
        "line_chars": [MIN_LINE_CHARS, MAX_LINE_CHARS],
        "vocab_sizes": preset["vocab"],
        "actual_vocab_sizes": actual_vocab,
        "conditions": {f: list(conditions_for(f)) for f in preset["vocab"]},
        "spm_settings": SPM_SETTINGS,
        "real_tokenizers_run": not args.skip_real,
        "real_corpus_lines": None if args.skip_real else min(REAL_CORPUS_LINES, len(data["test"])),
        "versions": _versions(),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"done: {res_dir} and {fig_dir}")


if __name__ == "__main__":
    main()
