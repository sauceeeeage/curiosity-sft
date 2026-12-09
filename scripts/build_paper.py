"""Build the paper: copy the generated figures and tables that paper/main.tex uses into paper/ (so paper/ is
self-contained, e.g. for Overleaf; stale copies are removed), compile with pdflatex + bibtex, and report
errors, undefined references and citations, overfull boxes wider than 2 pt, "??" in the text, the page
count and the page where the references start. Then pack main.pdf and the figure PNGs into
exports/paper_bundle.zip (gitignored).

Sources (run these first; this script only copies their output):
- scripts/paper_figs.py      -> figures/paper_final/*.{pdf,png}, results/tables/paper/*.tex
- scripts/appendix_tables.py -> results/tables/appendix/*.tex
- scripts/paper_figures.py   -> figures/paper/*.{pdf,png} (the skeleton's appendix figures)
Usage: uv run python scripts/build_paper.py
"""

import glob
import os
import re
import shutil
import subprocess

PAPER = "paper"
FIG_DIRS = ["figures/paper_final", "figures/paper"]
TAB_DIRS = {"tables": ["results/tables/paper"], "tables/appendix": ["results/tables/appendix", "results/tables/paper"]}
BUNDLE = "exports/paper_bundle"


def used():
    tex = open(f"{PAPER}/main.tex").read()
    tex = "\n".join(line.split("%")[0] if not line.lstrip().startswith("%") else "" for line in tex.splitlines())
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    tabs = re.findall(r"\\input\{(tables/[^}]+)\}", tex)
    return figs, tabs


def find(name, dirs):
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise SystemExit(f"missing source for {name} (looked in {dirs})")


def sync():
    figs, tabs = used()
    keep = set()
    for f in figs:
        dst = f"{PAPER}/figures/{f}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(find(f, FIG_DIRS), dst)
        keep.add(os.path.normpath(dst))
    for t in tabs:
        sub, name = os.path.dirname(t), os.path.basename(t)
        dst = f"{PAPER}/{t}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(find(name, TAB_DIRS[sub]), dst)
        keep.add(os.path.normpath(dst))
    removed = []
    for p in glob.glob(f"{PAPER}/figures/**/*", recursive=True) + glob.glob(f"{PAPER}/tables/**/*", recursive=True):
        if os.path.isfile(p) and os.path.normpath(p) not in keep:
            os.remove(p)
            removed.append(p)
    print(f"copied {len(keep)} files into {PAPER}/; removed {len(removed)} stale copies")
    return figs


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
    overfull = re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\) (.*)", log)
    big = [(float(w), where) for w, where in overfull if float(w) > 2.0]
    pages = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
    bib_warn = re.findall(r"^Warning--.*", blg, re.M)
    txt = subprocess.run(["pdftotext", f"{PAPER}/main.pdf", "-"], capture_output=True, text=True).stdout
    pages_txt = txt.split("\f")
    ref_page = next((i + 1 for i, p in enumerate(pages_txt) if re.search(r"^\s*References\s*$", p, re.M)), None)
    qq = txt.count("??")
    print(f"pages: {pages.group(1) if pages else '?'}; references start on page {ref_page}; errors: {len(errors)}; "
          f"undefined refs/cites: {len(undefined)}; overfull boxes > 2pt: {len(big)} "
          f"(max {max([float(w) for w, _ in overfull], default=0):.1f}pt); '??' in text: {qq}; bibtex warnings: {len(bib_warn)}")
    for e in errors[:10] + undefined[:10] + bib_warn[:10]:
        print("  ", e)
    for w, where in big:
        print(f"   overfull {w:.1f}pt {where}")
    return not errors and not undefined and not big and qq == 0


def bundle(figs):
    """main.pdf and the PNG of every figure the paper uses, zipped (exports/ is gitignored)."""
    if os.path.isdir(BUNDLE):
        shutil.rmtree(BUNDLE)
    os.makedirs(f"{BUNDLE}/figures")
    shutil.copyfile(f"{PAPER}/main.pdf", f"{BUNDLE}/main.pdf")
    missing = []
    for f in figs:
        png = os.path.splitext(f)[0] + ".png"
        try:
            shutil.copyfile(find(png, FIG_DIRS), f"{BUNDLE}/figures/{png}")
        except SystemExit:
            missing.append(png)
    if missing:
        print("no PNG for:", ", ".join(missing))
    z = shutil.make_archive(BUNDLE, "zip", root_dir="exports", base_dir="paper_bundle")
    print("bundle:", os.path.abspath(z))


if __name__ == "__main__":
    figs = sync()
    ok = build()
    bundle(figs)
    raise SystemExit(0 if ok else 1)
