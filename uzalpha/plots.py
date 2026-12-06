"""Figures for the results (matplotlib, PNG).

Colour always follows the text condition, never the rank of a line:
the old alphabet is blue, apostrophe typing orange, Ö/Ğ-only teal and the
full reform purple, in every figure. The four colours were checked for
colour-blind separation and contrast on a white background.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

CONDITION_ORDER = ["old", "old_apostrophe", "og_only", "new"]
COLORS = {"old": "#257de0", "old_apostrophe": "#eb6834", "og_only": "#0a9d8f", "new": "#5f4ac8"}
LABELS = {
    "old": "old alphabet, correct ʻ (U+02BB)",
    "old_apostrophe": "old alphabet typed with ' (U+0027)",
    "og_only": "Ö/Ğ only (Sh, Ch kept)",
    "new": "new alphabet (Ö, Ğ, Ş, Ç)",
}
FAMILY_LABELS = {
    "spm": "SentencePiece BPE (defaults)",
    "spm_noscript": "SentencePiece BPE, split_by_unicode_script=False",
    "bytelevel": "byte-level BPE (GPT-2 style)",
}
SPLIT_LABELS = {"test": "in-domain test (books)", "ood": "out-of-domain test (news)"}

SPELLING_ORDER = ["apostrophe", "left_quote", "backtick", "new_alphabet"]
SPELLING_COLORS = {"apostrophe": "#eb6834", "left_quote": "#257de0", "backtick": "#0a9d8f", "new_alphabet": "#5f4ac8"}
SPELLING_HATCH = {"backtick": "///"}  # second cue for the blue/teal pair
SPELLING_LABELS = {
    "apostrophe": "Oʻ typed as O' (U+0027)",
    "left_quote": "Oʻ typed as O‘ (U+2018)",
    "backtick": "Oʻ typed as O` (backtick)",
    "new_alphabet": "new alphabet (Ö, Ğ, Ş, Ç)",
}

plt.rcParams.update({
    "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def _vocab_axis(ax, sizes) -> None:
    sizes = sorted(set(int(s) for s in sizes))
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1024:g}k" if v >= 1024 else f"{v:g}"))
    if len(sizes) == 1:
        ax.set_xlim(sizes[0] / 1.5, sizes[0] * 1.5)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("vocabulary size (log₂ scale)")


def _save(fig, out: Path) -> None:
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fertility(df: pd.DataFrame, family: str, split: str, out: Path) -> None:
    """Tokens per word against vocabulary size, one line per text condition."""
    d = df[(df.family == family) & (df.split == split)]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for cond in CONDITION_ORDER:
        s = d[d.condition == cond].sort_values("vocab_size")
        if len(s):
            # The baseline is drawn dashed and on top with a smaller marker,
            # so it stays visible when another condition has identical values.
            is_base = cond == "old"
            ax.plot(s.vocab_size, s.fertility, "--o" if is_base else "-o", color=COLORS[cond],
                    lw=2, ms=8 if is_base else 11, markeredgecolor="white", markeredgewidth=1.5,
                    label=LABELS[cond], zorder=4 if is_base else 3)
    _vocab_axis(ax, d.vocab_size)
    ax.set_ylabel("fertility (tokens per word, lower is better)")
    ax.set_title(f"Fertility: {FAMILY_LABELS.get(family, family)}\n{SPLIT_LABELS.get(split, split)}",
                 loc="left", fontsize=11)
    ax.legend(title="text condition", alignment="left", fontsize=9, title_fontsize=9)
    _save(fig, out)


def plot_savings(df: pd.DataFrame, out: Path) -> None:
    """% fewer tokens than the old alphabet: one panel per tokenizer family and test split."""
    families = [f for f in FAMILY_LABELS if f in set(df.family)]
    splits = [s for s in SPLIT_LABELS if s in set(df.split)]
    fig, axes = plt.subplots(len(families), len(splits), figsize=(5.2 * len(splits), 3.2 * len(families)),
                             sharey=True, squeeze=False)
    shown = []
    for i, family in enumerate(families):
        for j, split in enumerate(splits):
            ax = axes[i][j]
            d = df[(df.family == family) & (df.split == split)]
            piv = d.pivot_table(index="vocab_size", columns="condition", values="tokens").sort_index()
            ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
            for cond in CONDITION_ORDER[1:]:
                if cond in piv.columns and "old" in piv.columns:
                    saving = 100 * (1 - piv[cond] / piv["old"])
                    ax.plot(saving.index, saving.values, "-o", color=COLORS[cond], lw=2, ms=8,
                            markeredgecolor="white", markeredgewidth=1.5, label=LABELS[cond], zorder=3)
                    if cond not in shown:
                        shown.append(cond)
            _vocab_axis(ax, piv.index)
            if i < len(families) - 1:
                ax.set_xlabel("")
            ax.set_title(f"{FAMILY_LABELS[family]}\n{SPLIT_LABELS[split]}", loc="left", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("% fewer tokens than old")
    handles = [plt.Line2D([], [], color=COLORS[c], lw=2, marker="o", ms=8, markeredgecolor="white",
                          label=LABELS[c]) for c in shown]
    fig.suptitle("Token savings relative to the old alphabet (correct ʻ); above 0 = fewer tokens",
                 x=0.01, ha="left", fontsize=12)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.0), ncol=len(handles),
               title="text condition", alignment="left", fontsize=9, title_fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out)


def plot_real(df: pd.DataFrame, out: Path) -> None:
    """Production tokenizers: % tokens relative to the correct ʻ spelling of the same text."""
    if df.empty:
        print("no production tokenizers loaded: skipping real_tokenizers.png")
        return
    piv = df.pivot_table(index="tokenizer", columns="spelling", values="vs_correct_pct")
    order = [c for c in SPELLING_ORDER if c in piv.columns]
    tokenizers = list(dict.fromkeys(df.tokenizer))  # keep load order: GPT first, then HF models
    piv = piv.loc[tokenizers, order]
    n, k = len(tokenizers), len(order)
    width = 0.8 / k
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * n + 2), 4.6))
    ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
    for j, sp in enumerate(order):
        xs = [i - 0.4 + width * (j + 0.5) for i in range(n)]
        ax.bar(xs, piv[sp].values, width, color=SPELLING_COLORS[sp], edgecolor="white", linewidth=2,
               hatch=SPELLING_HATCH.get(sp), label=SPELLING_LABELS[sp], zorder=2)
    ax.set_xticks(range(n), tokenizers, color=INK)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% tokens vs correct ʻ (0 = same as Oʻ)")
    ax.set_title("Production tokenizers: the same Uzbek text in different spellings\n"
                 "above 0 = more tokens than the correct ʻ (U+02BB), below 0 = fewer",
                 loc="left", fontsize=11)
    ax.legend(title="spelling", alignment="left", fontsize=9, title_fontsize=9,
              loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, out)
