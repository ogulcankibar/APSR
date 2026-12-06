# -*- coding: utf-8 -*-
"""
11_top15_tables.py
------------------
Top-15 parameters per backend under each test, as ready-to-use tables.

For every backend it emits one table with the 15 highest-ranked parameters by
the Sweep Test score on the left and the 15 highest by the Sobol Test output
variance on the right — the same layout as the TorchSynth table in the main
paper, so the five can be dropped into the supplementary unchanged.

Pure post-processing: reads results_v2/parameter_reference.csv (written by
09_parameter_reference.py) and renders nothing.

Output:
    results_v2/top15_tables.md    browsable in the repository
    results_v2/top15_tables.tex   \\input-able; one table per backend

Usage:
    python 11_top15_tables.py
    python 11_top15_tables.py --n 10        # top-10 instead of top-15
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import runlog

RESULTS_ROOT = ROOT / "results_v2"
SYNTHS = ["TorchSynth", "Pyo", "Pedalboard", "Csound", "FluidSynth"]
KEY = {"TorchSynth": "torchsynth", "Pyo": "pyo", "Pedalboard": "pedalboard",
       "Csound": "csound", "FluidSynth": "fluidsynth"}


def tex_escape(s: str) -> str:
    s = s.replace("→", r"$\rightarrow$")
    for ch in ("&", "%", "#"):
        s = s.replace(ch, "\\" + ch)
    return s.replace("_", r"\_")


def fmt_v(v: float) -> str:
    """Compact, readable variance: thousands separated, no clutter."""
    if v >= 1000:
        return f"{v:,.0f}".replace(",", "\\,")
    if v >= 1:
        return f"{v:.1f}"
    if v == 0:
        return "0"
    return f"{v:.2g}"


def load() -> dict[str, list[dict]]:
    path = RESULTS_ROOT / "parameter_reference.csv"
    if not path.exists():
        print(f"  ERROR: {path} not found — run 09_parameter_reference.py first.")
        sys.exit(1)
    rows: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["synth"], []).append(r)
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="Top-N tables per backend")
    ap.add_argument("--n", type=int, default=15, help="rows per list (default 15)")
    args = ap.parse_args()

    log_path = runlog.start("11_top15_tables", tag=f"top{args.n}")
    print(f"  Log file: {log_path}\n")

    data = load()
    N = args.n
    md, tex = [], []

    md.append(f"# Top-{N} parameters per backend\n")
    md.append("Two lists per backend: the highest Sweep Test scores $S_i$, and "
              "the highest Sobol Test output variances $V_i$ (log-STFT map, "
              "$K = 128$). `Identifier` is the exact parameter name used by "
              "the backend wrapper and by every result CSV and audio folder; "
              "`Parameter` is its readable form. Ranks are average ranks, so "
              "tied parameters share a fractional rank.\n")

    for disp in SYNTHS:
        rows = data.get(disp, [])
        if not rows:
            print(f"  [{disp}] no rows — skipped")
            continue
        by_s = sorted(rows, key=lambda r: float(r["S_rank"]))[:N]
        by_v = sorted(rows, key=lambda r: float(r["V_rank"]))[:N]
        print(f"  [{disp}] {len(rows)} parameters -> top-{N} on both lists")

        # ── Markdown: one table per test, with the code identifier ───────────
        md.append(f"\n## {disp}\n")
        md.append(f"### by Sweep Test $S_i$\n")
        md.append("| Rank | Parameter | Identifier | $S_i$ |")
        md.append("|---:|---|---|---:|")
        for a in by_s:
            md.append(f"| {float(a['S_rank']):.1f} | {a['parameter']} | "
                      f"`{a['identifier']}` | {float(a['S_i']):.3f} |")
        md.append(f"\n### by Sobol Test $V_i$\n")
        md.append("| Rank | Parameter | Identifier | $V_i$ |")
        md.append("|---:|---|---|---:|")
        for b in by_v:
            md.append(f"| {float(b['V_rank']):.1f} | {b['parameter']} | "
                      f"`{b['identifier']}` | {float(b['V_log_stft']):,.0f} |")

        # ── LaTeX ────────────────────────────────────────────────────────────
        tex.append(r"\begin{table}[t]")
        tex.append(r"\centering")
        tex.append(r"\scriptsize")
        tex.append(r"\setlength{\tabcolsep}{3.5pt}")
        tex.append(r"\begin{tabular}{@{}rlc@{\hskip 10pt}rlr@{}}")
        tex.append(r"\toprule")
        tex.append(r"\multicolumn{3}{c}{by Sweep Test $S_i$} & "
                   r"\multicolumn{3}{c}{by Sobol Test $V_i$} \\")
        tex.append(r"\cmidrule(r){1-3} \cmidrule(l){4-6}")
        tex.append(r"Rank & Parameter & $S_i$ & Rank & Parameter & $V_i$ \\")
        tex.append(r"\midrule")
        for a, b in zip(by_s, by_v):
            tex.append(
                f"{float(a['S_rank']):.1f} & \\texttt{{{tex_escape(a['identifier'])}}} & "
                f"{float(a['S_i']):.2f} & {float(b['V_rank']):.1f} & "
                f"\\texttt{{{tex_escape(b['identifier'])}}} & "
                f"{fmt_v(float(b['V_log_stft']))} \\\\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}")
        tex.append(f"\\caption{{{disp} — top-{N} parameters by the Sweep Test "
                   f"score $S_i$ (left) and by the Sobol Test variance $V_i$ "
                   f"(right), named by their backend identifiers.}}")
        tex.append(f"\\label{{tab:top{N}_{KEY[disp]}}}")
        tex.append(r"\end{table}")
        tex.append("")

    md_path = RESULTS_ROOT / f"top{N}_tables.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    tex_path = RESULTS_ROOT / f"top{N}_tables.tex"
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")

    print(f"\n  Markdown -> {md_path}")
    print(f"  LaTeX    -> {tex_path}")
    print(f"  Paste the LaTeX into the supplementary, or \\input the file.")


if __name__ == "__main__":
    main()
