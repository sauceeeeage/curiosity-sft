"""Appendix tables as LaTeX (M12; decisions 36.6 and 37). Each one is converted from a table that an
analysis script already generated into results/*/tables.md, so every number keeps its source; nothing
is recomputed here. Output: results/tables/appendix/<name>.tex (booktabs tabular only; the caption is
written in the paper) and results/tables/appendix/README.md, which lists each table's source and its
width when typeset in Times at \\small, against the AAAI column (3.3 in) and page (7 in) widths.

Usage: uv run python scripts/appendix_tables.py   (needs pdflatex for the width check)
"""

import os
import re
import shutil
import subprocess
import tempfile

OUT = "results/tables/appendix"
# (name, source tables.md, heading prefix, which table under that heading: 0 = first[, columns to keep])
# Tables too wide for the page even at \scriptsize are split by columns (scores / data mix).
TABLES = [
    ("A1_exp1b", "results/exp1b/tables.md", "### Exp 1b with its Exp 1a comparisons", 0),
    ("A1_exp1b_paired", "results/exp1b/tables.md", "### Paired differences", 0),
    ("A2_m5_scores", "results/m5/tables.md", "### M5: full fine-tuning vs LoRA", 0, [0, 1, 2, 3, 4, 5, 6, 7]),
    ("A2_m5_data", "results/m5/tables.md", "### M5: full fine-tuning vs LoRA", 0, [0, 1, 8, 9, 10, 11]),
    ("A2_m5_vs_rand", "results/m5/tables.md", "### Method minus RAND, same seed, within each mode", 0),
    ("A2_m5_natwarm", "results/m5/tables.md", "### Ablation (decision 34.4", 0),
    ("A3_exp1b_compute", "results/exp1b/tables.md", "### Compute by category", 0),
    ("A3_exp3_views", "results/exp3/tables.md", "### Curve-based views", 0),
    ("A5_junk", "results/junk20/tables.md", "### Junk-cluster stress test", 0),
    ("A5_junk_vs_rand", "results/junk20/tables.md", "### Main comparisons (pre-set)", 0),
    ("A6_followups", "results/exp2-followup/tables.md", "### Exp 2 follow-ups (added after M6)", 0),
    ("A6_followups_vs_shuffled", "results/exp2-followup/tables.md", "### Each arm minus shuffled", 0),
    ("A6_lpabs_replay", "results/exp2-lpabs/tables.md", "### LP-abs order replay: LP-abs's examples", 0),
    ("A6_lpabs_vs_original", "results/exp2-lpabs/tables.md", "### LP-abs order replay (decision 35.5)", 0),
    ("A7_exp3_scores", "results/exp3/tables.md", "### Exp 3: teachers vs SELF and RAND", 0, [0, 1, 2, 3, 4, 5, 6]),
    ("A7_exp3_data", "results/exp3/tables.md", "### Exp 3: teachers vs SELF and RAND", 0, [0, 7, 8, 9, 10, 11, 12]),
    ("A7_tllm_shuffled", "results/exp3-followups/tables.md", "### 2. T-LLM-SHUFFLED ablation", 0),
    ("A7_tlearn_5seeds", "results/exp3-followups/tables.md", "### 1. T-LEARN on 5 paired seeds", 0),
    ("A8_m8_gate", "results/joint/tables.md", "### J1(a) gate", 0),
    ("A8_m8_j1", "results/joint/tables.md", "### J1: which domains vs which order", 0),
    ("A8_m8_j2_cost", "results/joint/tables.md", "### J2: an 8th random-token domain", 1),
    ("A9_exp1a_full", "results/exp1a/tables.md", "### Table 1: Exp 1a, seeds 0–2", 0),
    ("A9_exp1a_vs_rand", "results/exp1a/tables.md", "### Paired with RAND", 0),
    ("A9_exp1a_five_seeds", "results/exp1a/tables.md", "### Five seeds (0–4)", 0),
    ("A9_exp1a_additions_scores", "results/exp1a/tables.md", "### Additions", 0, [0, 1, 2, 3, 4, 5, 6]),
    ("A9_exp1a_additions_data", "results/exp1a/tables.md", "### Additions", 0, [0, 1, 7, 8, 9]),
    ("A10_eval_noise", "results/eval_repeat/tables.md", "### Repeat-evaluation check", 0),
    ("A11_boredom", "results/human_likeness/tables.md", "### 1. Boredom check", 0),
    ("A11_repeat_case", "results/human_likeness/tables.md", "### 1. Boredom check", 1),
    ("A11_gold_self", "results/human_likeness/tables.md", "### 2. GOLD-self after the fact", 0),
    ("A11_junk_gold_self", "results/human_likeness/tables.md", "### [post hoc, decision 37.3] Junk test", 0),
]
SUBS = [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("$", "\\$"),
        ("±", "$\\pm$"), ("−", "$-$"), ("×", "$\\times$"), ("ρ", "$\\rho$"), ("Δ", "$\\Delta$"), ("≥", "$\\geq$"),
        ("≤", "$\\leq$"), ("τ", "$\\tau$"), ("ε", "$\\varepsilon$"), ("α", "$\\alpha$"), ("→", "$\\rightarrow$"),
        ("≈", "$\\approx$"), ("…", "\\ldots{}"), ("†", "$^\\dagger$"), ("✓", "yes"), ("~", "$\\sim$")]
COL_PT, PAGE_PT = 3.3 * 72.27, 7.0 * 72.27


def tex(cell: str) -> str:
    cell = cell.strip()
    for a, b in SUBS:
        cell = cell.replace(a, b)
    cell = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", cell)
    cell = re.sub(r"`(.+?)`", r"\\texttt{\1}", cell)
    return cell


def find_table(path: str, heading: str, which: int) -> list[list[str]]:
    lines = open(path).read().split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    tables, cur = [], []
    for line in lines[start + 1:]:
        if line.startswith("### "):
            break
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    rows = [[c for c in t.strip().strip("|").split("|")] for t in tables[which] if not re.match(r"^\|[-|: ]+\|$", t.strip())]
    return rows


# The paper's names for things the results tables call by their internal names (paper appendix, Dec 9): the
# column headers, and the one-time cost items in the Exp 3 views table. Words only; no number changes.
HEADER_NAMES = [("Macro target loss (diagnostic)", "Topic-balanced (diagnostic)"), ("Macro target loss", "Topic-balanced"),
                ("Target loss (clean held-out)", "Main test (clean held-out)"), ("Target loss", "Main test"),
                ("Effective clusters", "Effective topics")]
CELL_NAMES = [("probe_loss_round0", "round-0 probe losses"), ("probe_loss_teacher", "7B probe losses"),
              ("cluster_descriptions", "topic descriptions")]


def paper_names(cell: str, names) -> str:
    for a, b in names:
        cell = cell.replace(a, b)
    return cell


def header(cell: str, width: int = 13) -> str:
    """Wrap a long header label onto stacked lines (greedy, about `width` characters per line)."""
    cell = paper_names(cell, HEADER_NAMES)
    words, lines = cell.strip().split(), []
    for w in words:
        if lines and len(lines[-1]) + 1 + len(w) <= width:
            lines[-1] += " " + w
        else:
            lines.append(w)
    if len(lines) <= 1:
        return tex(cell)
    return "\\begin{tabular}[b]{@{}c@{}}" + "\\\\".join(tex(x) for x in lines) + "\\end{tabular}"


def align(rows: list[list[str]], j: int) -> str:
    """Right-align a column of numbers, left-align a column of words."""
    body = [r[j].strip() for r in rows[1:] if j < len(r) and r[j].strip() not in ("", "–", "-")]
    numeric = all(re.match(r"^[*]*[-+−]?[\d.,]+", c) for c in body)
    return "r" if numeric else "l"


def to_latex(rows: list[list[str]], src: str) -> str:
    n = max(len(r) for r in rows)
    out = [f"% Generated by scripts/appendix_tables.py from {src}; do not edit by hand.",
           "\\begin{tabular}{@{}l" + "".join(align(rows, j) for j in range(1, n)) + "@{}}", "\\toprule",
           " & ".join(header(c) for c in rows[0]) + " \\\\", "\\midrule"]
    for r in rows[1:]:
        out.append(" & ".join(tex(paper_names(c, CELL_NAMES)) for c in r + [""] * (n - len(r))) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


SIZES = ["small", "scriptsize"]  # in aaai2027.sty, \\footnotesize is 9 pt like \\small; \\scriptsize is 7 pt


def widths(paths: list[str]) -> dict[tuple[str, str], float]:
    """Typeset each table with the paper's own style file (paper/aaai2027.sty: newtxtext, AAAI sizes) at
    each size and return its width in pt."""
    with tempfile.TemporaryDirectory() as d:
        shutil.copyfile("paper/aaai2027.sty", os.path.join(d, "aaai2027.sty"))
        body = "\n".join(f"\\sbox\\tb{{\\{sz}\\input{{{os.path.abspath(p)}}}}}\\typeout{{W:{sz}:{os.path.basename(p)}:\\the\\wd\\tb}}"
                         for p in paths for sz in SIZES)
        doc = ("\\documentclass[letterpaper]{article}\\usepackage{aaai2027}\\usepackage{booktabs}"
               "\\begin{document}\\newsavebox\\tb\n" + body + "\n\\end{document}\n")
        with open(os.path.join(d, "w.tex"), "w") as f:
            f.write(doc)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "w.tex"], cwd=d, capture_output=True)
        log = open(os.path.join(d, "w.log"), encoding="latin1").read()
    return {(m.group(1), m.group(2)): float(m.group(3)) for m in re.finditer(r"W:(\w+):([^:]+\.tex):([\d.]+)pt", log)}


def set_size(path: str, size: str) -> None:
    """Write the chosen font size into the table file (after its comment lines), so the paper uses it."""
    lines = [x for x in open(path).read().split("\n") if not re.match(r"^\\(small|scriptsize)$", x)]
    i = next(k for k, x in enumerate(lines) if not x.startswith("%"))
    lines.insert(i, f"\\{size}")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def short_source(name: str) -> str:
    """Shorter Tulu 3 / KodCode source names for the cluster table (prefixes, decontamination tags and
    size suffixes dropped; the full names are in results/main_purity.csv)."""
    n = re.sub(r"^(allenai/tulu-3-sft-|tulu_v3\.9_)", "", name)
    n = re.sub(r"_decontaminated", "", n)
    n = re.sub(r"_(\d+k|\d{4,})$", "", n)
    return n


def planted_rows() -> list[str]:
    """NOISE and REPEAT rows for A4 (Dec 9): size, the sources their prompts came from, checkable share and mean
    tokens, computed from data/pools/main/pool.parquet; the description says how each was built (PLAN 2.3)."""
    import pandas as pd
    p = pd.read_parquet("data/pools/main/pool.parquet", columns=["kind", "cluster", "orig_source", "verifiable", "n_tokens", "messages"])
    out = []
    for kind in ("noise", "repeat"):
        x = p[p.kind == kind]
        vc = x.orig_source.value_counts(normalize=True)
        if kind == "noise":
            desc = "Planted NOISE: real prompts whose replies are replaced by random tokens of the same length."
        else:
            reps = x.messages.apply(str).value_counts()
            assert reps.min() == reps.max()
            desc = f"Planted REPEAT: {len(reps)} real examples, each repeated {reps.iloc[0]} times."
        out.append(f"{int(x.cluster.iloc[0])} & {len(x):,} & {tex(short_source(vc.index[0].split("/")[-1]))} ({100 * vc.iloc[0]:.0f}\\%) & "
                   f"{tex(short_source(vc.index[1].split("/")[-1]))} & {100 * x.verifiable.mean():.0f}\\% & {x.n_tokens.mean():.0f} & {tex(desc)} \\\\")
    return out


def cluster_table() -> list[tuple[str, str, int]]:
    """A4 (decision 38.3): one row per real cluster, from results/main_purity.csv (size, sources,
    checkable share, mean tokens) and results/main/cluster_descriptions.csv (the judge's sentence).
    Split in two halves (clusters 0-15, 16-31) so each fits a page as table* at \\scriptsize."""
    import pandas as pd
    p = pd.read_csv("results/main_purity.csv").sort_values("cluster")
    d = pd.read_csv("results/main/cluster_descriptions.csv").set_index("cluster")["description"]
    sep = "@{\\hspace{4pt}}"
    made = []
    for part, rows in enumerate((p.iloc[: len(p) // 2], p.iloc[len(p) // 2:]), start=1):
        out = ["% Generated by scripts/appendix_tables.py from results/main_purity.csv and "
               "results/main/cluster_descriptions.csv; do not edit by hand.",
               f"% Part {part} of 2. Source names shortened (prefixes, decontamination tags and size suffixes dropped).",
               "\\begin{tabular}{@{}r" + sep + "r" + sep + "p{1.45in}" + sep + "p{1.55in}" + sep + "r" + sep + "r" + sep + "p{2.2in}@{}}",
               "\\toprule",
               "ID & Size & Top source (share) & Second source & Checkable & Tokens & Description (judge) \\\\", "\\midrule"]
        for _, r in rows.iterrows():
            out.append(f"{r['cluster']} & {r['size']:,} & {tex(short_source(r['top_source']))} ({100 * r['top_share']:.0f}\\%) & "
                       f"{tex(short_source(r['second_source']))} & {100 * r['verifiable_share']:.0f}\\% & {r['mean_tokens']:.0f} & "
                       f"{tex(d[r['cluster']])} \\\\")
        if part == 2:  # the two planted topics (paper appendix D, Dec 9), from the pool itself
            out += ["\\midrule"] + planted_rows()
        out += ["\\bottomrule", "\\end{tabular}"]
        path = os.path.join(OUT, f"A4_clusters_part{part}.tex")
        with open(path, "w") as f:
            f.write("\n".join(out) + "\n")
        made.append((f"A4_clusters_part{part}", path, len(rows)))
    return made


def main():
    os.makedirs(OUT, exist_ok=True)
    made = []
    for name, path, n in cluster_table():
        made.append((name, "results/main_purity.csv + results/main/cluster_descriptions.csv", "### (real clusters)", path, n))
    for name, src, heading, which, *cols in TABLES:
        rows = find_table(src, heading, which)
        if cols:
            rows = [[r[i] for i in cols[0]] for r in rows]
        p = os.path.join(OUT, f"{name}.tex")
        with open(p, "w") as f:
            f.write(to_latex(rows, src))
        made.append((name, src, heading, p, len(rows) - 1))
    w = widths([m[3] for m in made])
    L = ["# Appendix tables (generated by `scripts/appendix_tables.py`)", "",
         "Each `.tex` file is a booktabs `tabular`, converted from the named generated table, with its font size set in "
         "the file; write the caption in the paper. Widths: typeset with `paper/aaai2027.sty` (newtxtext; there "
         "`\\footnotesize` is 9 pt like `\\small`). Size = the largest size whose width fits the AAAI page "
         "(7 in = 505.9 pt, `table*`); Fits says whether it also fits a column (3.3 in = 238.5 pt).", "",
         "| File | Rows | Width at \\small / \\scriptsize (pt) | Size | Fits | Source |", "|---|---|---|---|---|---|"]
    for name, src, heading, p, nrows in made:
        b = os.path.basename(p)
        ws = dict(zip(SIZES, [w.get((sz, b), float("nan")) for sz in SIZES]))
        size = "scriptsize" if name.startswith("A4_clusters") else next((sz for sz in SIZES if ws[sz] <= PAGE_PT), None)
        if size is None:
            raise SystemExit(f"{name} is too wide for the page even at \\scriptsize: split it")
        set_size(p, size)
        fits = "column" if ws[size] <= COL_PT else "page (table*)"
        L.append(f"| `{name}.tex` | {nrows} | {ws['small']:.0f} / {ws['scriptsize']:.0f} | \\{size} | {fits} | `{src}`, \"{heading[4:]}\" |")
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
