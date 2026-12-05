"""Build the paper skeleton (STATUS decision 38.6): copy the generated figures and tables into paper/
(so paper/ is self-contained, e.g. for Overleaf), then compile paper/main.tex with pdflatex + bibtex and
report errors, undefined references and overfull boxes wider than 1 pt.

Run scripts/paper_figures.py and scripts/appendix_tables.py first; this script only copies their output.
Usage: uv run python scripts/build_paper.py
"""

import glob
import os
import re
import shutil
import subprocess

PAPER = "paper"


def sync():
    os.makedirs(f"{PAPER}/figures", exist_ok=True)
    os.makedirs(f"{PAPER}/tables/appendix", exist_ok=True)
    n = 0
    for p in glob.glob("figures/paper/*.pdf"):
        shutil.copyfile(p, f"{PAPER}/figures/{os.path.basename(p)}")
        n += 1
    shutil.copyfile("results/tables/table1.tex", f"{PAPER}/tables/table1.tex")
    for p in glob.glob("results/tables/appendix/*.tex"):
        shutil.copyfile(p, f"{PAPER}/tables/appendix/{os.path.basename(p)}")
        n += 1
    print(f"copied {n + 1} files into {PAPER}/")


def run(cmd):
    return subprocess.run(cmd, cwd=PAPER, capture_output=True, text=True, errors="replace")


def build():
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
        r = run(cmd)
        if cmd[0] == "bibtex" and ("error" in r.stdout.lower()):
            print(r.stdout[-1500:])
    log = open(f"{PAPER}/main.log", encoding="latin1").read()
    blg = open(f"{PAPER}/main.blg", encoding="latin1").read() if os.path.exists(f"{PAPER}/main.blg") else ""
    errors = re.findall(r"^! .*", log, re.M)
    undefined = re.findall(r"LaTeX Warning: (?:Citation|Reference) `[^']+' .*undefined", log)
    overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log)]
    pages = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
    bib_warn = re.findall(r"^Warning--.*", blg, re.M)
    print(f"pages: {pages.group(1) if pages else '?'}; errors: {len(errors)}; undefined refs/cites: {len(undefined)}; "
          f"overfull boxes > 1pt: {sum(x > 1 for x in overfull)} (max {max(overfull, default=0):.1f}pt); "
          f"bibtex warnings: {len(bib_warn)}")
    for e in errors[:10] + undefined[:10] + bib_warn[:10]:
        print("  ", e)
    return not errors and not undefined


if __name__ == "__main__":
    sync()
    raise SystemExit(0 if build() else 1)
