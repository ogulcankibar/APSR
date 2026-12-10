# -*- coding: utf-8 -*-
"""
09_parameter_reference.py
-------------------------
Supplementary material (revision item 5b): the complete per-parameter tables
that would swamp the paper if printed in it.

For every backend, every analysed parameter is listed with its readable name,
its code identifier, its physical range, its mapping from [0, 1] and its
value at the anchor p = 0.5 (from param_ranges.py; JAES revision P1-9,
reviewer R2-20), both scores, both ranks, the rank gap between the two
tests, and whether it is inert (numerically zero Sobol variance) or reaches a
mute transition. The parameters that are not analysed (FluidSynth's pinned
velocity and volume; the ten not-connected controls, TODO P0-14) are listed
after each table. Pure post-processing: reads the released result CSVs and
the wrappers' parameter tables only, renders nothing.

The earlier note here said a table of ranges "would carry no information"
because every parameter is normalised to [0, 1]. That was wrong: the
normalisation hides the physical range and the mapping, which differ between
patches (removed 2026-12-03, P1-9).

Input : results_v2/<synth>/validation_pairs_K<K>.csv   (03)
        results_v2/<synth>/gain_like_flags.csv         (06, optional)
        param_ranges.py                                (range, mapping, anchor)
Output: results_v2/parameter_reference.csv             (all backends, flat)
        results_v2/parameter_ranges.tex                (supplementary Tables
                                                        S9-S13, one per patch)
        results_v2/rank_lists<sfx>.tex                 (supplementary Tables
                                                        S17-S21: both ranks of
                                                        every parameter; no suffix
                                                        for the canonical _K128)
        ../PARAMETERS.md                               (browsable in the repo)

Usage:
    python 09_parameter_reference.py
    python 09_parameter_reference.py --v-suffix _K64
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import runlog
import param_ranges as PR
from param_display import pretty

RESULTS_ROOT = ROOT / "results_v2"
REPO_ROOT    = ROOT.parent

SYNTHS = ["torchsynth", "pyo", "pedalboard", "csound", "fluidsynth"]
_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}

# Below this the floor-subtracted variance is float residue, not a measurement
# (see the note in 03_correlation_validation.py).
ZERO_EPS = 1e-12

FIELDS = ["synth", "parameter", "identifier", "range", "mapping", "value_at_anchor",
          "S_i", "S_rank", "V_log_stft", "V_rank", "V_agg", "V_agg_rank", "rank_gap",
          "inert", "mute_transition"]


def load_flags(synth: str) -> dict[str, int]:
    """n_silent per parameter from the audio-corpus audit, if it was run."""
    path = RESULTS_ROOT / synth / "gain_like_flags.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["param_name"]] = int(row.get("n_silent", 0) or 0)
    return out


def collect(synth: str, vsfx: str) -> list[dict]:
    pairs = RESULTS_ROOT / synth / f"validation_pairs{vsfx}.csv"
    if not pairs.exists():
        print(f"  [{_DISPLAY[synth]}] SKIPPED — no {pairs.name}")
        return []
    silent = load_flags(synth)
    spec = PR.spec(synth)
    rows = []
    with open(pairs, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row["param_name"]
            v    = float(row["V_log_stft"])
            rng  = spec[name]
            if rng.note:
                raise SystemExit(f"  {name} is marked '{rng.note}' in param_ranges.py but "
                                 f"appears in {pairs.name}; re-finalise first.")
            rows.append({
                "synth":           _DISPLAY[synth],
                "parameter":       pretty(name),
                "identifier":      name,
                "range":           rng.range,
                "mapping":         rng.mapping,
                "value_at_anchor": rng.anchor,
                "S_i":             f"{float(row['S_i']):.6f}",
                "S_rank":          row["S_rank"],
                "V_log_stft":      f"{v:.6g}",
                "V_rank":          row["V_rank"],
                "V_agg":           f"{float(row.get('V_agg', 'nan')):.6f}",
                "V_agg_rank":      row.get("V_agg_rank", ""),
                "rank_gap":        row["rank_gap"],
                "inert":           int(v < ZERO_EPS),
                "mute_transition": int(silent.get(name, 0) > 0),
            })
    rows.sort(key=lambda r: float(r["S_rank"]))
    print(f"  [{_DISPLAY[synth]}] {len(rows)} parameters "
          f"({sum(r['inert'] for r in rows)} inert, "
          f"{sum(r['mute_transition'] for r in rows)} with a mute transition)")
    return rows


def write_markdown(all_rows: dict[str, list[dict]], vsfx: str, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Parameter reference\n\n")
        f.write("Supplementary material for **Automated Parameter Sensitivity "
                "Ranking in Audio Synthesis**.\n\n")
        f.write("Every analysed parameter of every backend, ordered by its "
                "Sweep Test rank, with its physical range, its mapping from the "
                "normalised value p in `[0,1]`, its value at the anchor "
                "p = 0.5, both scores, both ranks and the rank gap between the "
                "two tests. Ranges and mappings are those the wrapper code "
                "implements (`Code/param_ranges.py`); the supplementary "
                "material prints them per patch (Tables S9–S13).\n\n")
        f.write(f"Variance Test results are the canonical `{vsfx.lstrip('_')}` run. "
                "`inert` marks a numerically zero variance (the exported "
                "clips are mutually identical); `mute` marks a parameter that "
                "renders silence somewhere in its range. Ranks are average "
                "ranks, so tied parameters share a fractional rank.\n\n")
        for synth in SYNTHS:
            rows = all_rows.get(synth, [])
            if not rows:
                continue
            f.write(f"## {_DISPLAY[synth]} ({len(rows)} parameters)\n\n")
            f.write("| S rank | Parameter | Identifier | Range | Mapping | At p = 0.5 | "
                    "S_i | V rank | V (log-STFT) | gap | inert | mute |\n")
            f.write("|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|:--:|\n")
            # Ranks keep one decimal: tied parameters share a fractional
            # average rank (1.5, 3.5, ...), and rounding them to integers
            # would both hide the ties and print inconsistent values.
            for r in rows:
                f.write(f"| {float(r['S_rank']):.1f} | {r['parameter']} | "
                        f"`{r['identifier']}` | {_md(r['range'])} | {_md(r['mapping'])} | "
                        f"{_md(r['value_at_anchor'])} | {float(r['S_i']):.3f} | "
                        f"{float(r['V_rank']):.1f} | {r['V_log_stft']} | "
                        f"{r['rank_gap']} | {'x' if r['inert'] else ''} | "
                        f"{'x' if r['mute_transition'] else ''} |\n")
            excluded = [(n, rr) for n, rr in PR.spec(synth).items() if rr.note]
            if excluded:
                f.write(f"\nNot analysed ({len(excluded)}): "
                        + "; ".join(f"`{n}` ({rr.function}; {rr.note})" for n, rr in excluded)
                        + ".\n")
            f.write("\n")
    print(f"  Markdown -> {path}")


def _md(text: str) -> str:
    """Markdown table cell: escape the column separator."""
    return text.replace("|", "\\|")


# ── LaTeX tables for the supplementary material (P1-9) ───────────────────────

_TEX_CHARS = {
    "–": "--", "—": "---", "−": "$-$", "±": "$\\pm$", "×": "$\\times$", "÷": "$\\div$",
    "→": "$\\rightarrow$", "≈": "$\\approx$", "≥": "$\\geq$", "·": "$\\cdot$", "π": "$\\pi$",
    "⌊": "$\\lfloor$", "⌋": "$\\rfloor$", "α": "$\\alpha$", "₀": "$_0$", "|": "$|$",
    " ": "\\,", "%": "\\%", "&": "\\&", "#": "\\#", "_": "\\_",
}
_SUPS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻"
_SUP_PLAIN = "0123456789-"


def _tex(text: str, math_p: bool = False) -> str:
    """Unicode table text -> LaTeX. math_p sets a free-standing p in math italic."""
    out = re.sub(f"[{_SUPS}]+",
                 lambda m: "$^{" + m.group(0).translate(str.maketrans(_SUPS, _SUP_PLAIN)) + "}$",
                 text)
    out = "".join(_TEX_CHARS.get(c, c) for c in out)
    if math_p:
        out = re.sub(r"(?<![\\A-Za-z])p(?![A-Za-z])", "$p$", out)
    return out.replace("$$", "")          # merge adjacent inline math


def _tex_ids(pattern: str) -> str:
    body = (pattern.replace("_", "\\_").replace("{", "\\{").replace("}", "\\}")
            .replace(",", ",\\allowbreak "))
    return f"\\texttt{{{body}}}"


def write_latex(path: Path) -> None:
    """One full-width table per patch (supplementary Tables S9-S13).

    The captions stay short (author, 2026-12-04). The row and brace conventions, the
    power mapping, the MIDI-trigger note and the FluidSynth offset rule are stated in
    the supplementary text, section "Parameter Ranges and Mappings".
    """
    parts = ["% Generated by Code/09_parameter_reference.py from Code/param_ranges.py",
             "% (JAES revision P1-9). Do not edit by hand: change param_ranges.py and re-run 09."]
    for synth in SYNTHS:
        rows = PR.rows(synth)
        sp = PR.spec(synth)
        n_all = len(sp)
        n_an = n_all - sum(1 for r in sp.values() if r.note)
        count = (f"all $N = {n_an}$ analysed" if n_an == n_all
                 else f"$N = {n_an}$ of {n_all} analysed")
        cap = f"{_DISPLAY[synth]} patch: range, mapping and anchor value of every parameter ({count})."
        parts += ["", "\\begin{table*}[tp]", "\\centering", f"\\caption{{{cap}}}",
                  f"\\label{{tab:ranges_{synth}}}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
                  "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{4.4cm}"
                  ">{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}p{3.0cm}"
                  ">{\\raggedright\\arraybackslash}p{2.9cm}>{\\raggedright\\arraybackslash}p{1.7cm}@{}}",
                  "\\toprule",
                  "Parameters & Function & Range & Mapping & At $p = 0.5$ \\\\",
                  "\\midrule"]
        for r in rows:
            fn = _tex(r.function) + (f" ({_tex(r.note)})" if r.note else "")
            parts.append(f"{_tex_ids(r.ids)} & {fn} & {_tex(r.range)} & "
                         f"{_tex(r.mapping, math_p=True)} & {_tex(r.anchor, math_p=True)} \\\\")
        parts += ["\\bottomrule", "\\end{tabularx}", "\\end{table*}"]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"  LaTeX    -> {path}  ({len(SYNTHS)} tables)")


RANK_GROUPS = 3          # side-by-side column groups per table


def write_rank_tables(all_rows: dict[str, list[dict]], path: Path) -> None:
    """Both ranks of every analysed parameter, in Sweep Test order (supplementary
    Tables S17-S21, author's decision 2026-12-06 on reviewer #2's request to make
    the two rankings easier to compare). One full-width table per patch, the rows
    split into RANK_GROUPS column groups, filled column by column."""
    parts = ["% Generated by Code/09_parameter_reference.py from the result CSVs.",
             "% Do not edit by hand: re-run 09."]
    n_tables = 0
    for synth in SYNTHS:
        rows = all_rows.get(synth) or []
        if not rows:
            continue
        n_tables += 1
        per = -(-len(rows) // RANK_GROUPS)
        cols = [rows[g * per:(g + 1) * per] for g in range(RANK_GROUPS)]
        cap = (f"{_DISPLAY[synth]} patch: Sweep Test ($S$) and Variance Test ($V$) rank of "
               f"every parameter, in Sweep Test order.")
        spec = ("@{}" + "@{\\hspace{8pt}}".join([">{\\raggedright\\arraybackslash}Xrr"] * RANK_GROUPS)
                + "@{}")
        parts += ["", "\\begin{table*}[tp]", "\\centering", f"\\caption{{{cap}}}",
                  f"\\label{{tab:ranks_{synth}}}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
                  f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}", "\\toprule",
                  " & ".join(["Parameter & $S$ & $V$"] * RANK_GROUPS) + " \\\\", "\\midrule"]
        for i in range(per):
            cells = []
            for col in cols:
                if i < len(col):
                    r = col[i]
                    cells += [_tex(r["parameter"]), f"{float(r['S_rank']):g}",
                              f"{float(r['V_rank']):g}"]
                else:
                    cells += ["", "", ""]
            parts.append(" & ".join(cells) + " \\\\")
        parts += ["\\bottomrule", "\\end{tabularx}", "\\end{table*}"]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"  LaTeX    -> {path}  ({n_tables} rank tables)")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Supplementary per-parameter reference tables")
    ap.add_argument("--v-suffix", default="_K128", metavar="SFX",
                    help="Sobol run to report (default '_K128')")
    args = ap.parse_args()

    log_path = runlog.start("09_parameter_reference", tag=args.v_suffix)
    print(f"  Log file: {log_path}\n")

    problems = PR.check()
    if problems:
        print("  param_ranges.py is inconsistent with the wrappers:")
        for p in problems:
            print(f"    {p}")
        sys.exit(1)
    print("  param_ranges.py: every wrapper parameter has a range row (check passed)\n")

    all_rows = {s: collect(s, args.v_suffix) for s in SYNTHS}
    flat = [r for s in SYNTHS for r in all_rows.get(s, [])]
    if not flat:
        print("\n  Nothing to write — run 03_correlation_validation.py first.")
        return

    csv_path = RESULTS_ROOT / "parameter_reference.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(flat)
    print(f"\n  {len(flat)} parameters across "
          f"{sum(1 for s in SYNTHS if all_rows.get(s))} backends")
    print(f"  CSV      -> {csv_path}")
    write_markdown(all_rows, args.v_suffix, REPO_ROOT / "PARAMETERS.md")
    write_latex(RESULTS_ROOT / "parameter_ranges.tex")
    rank_sfx = "" if args.v_suffix == "_K128" else args.v_suffix
    write_rank_tables(all_rows, RESULTS_ROOT / f"rank_lists{rank_sfx}.tex")


if __name__ == "__main__":
    main()
