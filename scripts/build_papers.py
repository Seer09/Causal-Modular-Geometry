"""Build the CMG papers from LaTeX sources into ``papers/``.

Cross-platform replacement for a handwritten latexmk invocation:
runs latexmk per document (in ``latex/``, output to ``latex/build/``)
and copies the resulting PDFs to ``papers/``.

Usage (from the repository root):
    python scripts/build_papers.py              # Paper I-III + compendium (default)
    python scripts/build_papers.py --parts      # Parts I-IX instead
    python scripts/build_papers.py --all        # everything
Requires a TeX installation with latexmk/pdflatex/bibtex on PATH.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LATEX = ROOT / "latex"
BUILD = LATEX / "build"
OUT = ROOT / "papers"

PAPERS = ["CMG_Flagship", "CMG_Paper1_Foundations", "CMG_Paper2_ModularFlow", "CMG_Paper3_Entropy", "CMG_All"]
PARTS = [f"Part{i}_{name}" for i, name in enumerate(
    ["ProvenIngredients", "AxiomsTheorems", "NumericalMethods", "DimensionSpectra",
     "BW_Lorentz", "Homology", "Entropy", "HeightField", "Appendices"], start=1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", action="store_true", help="build Parts I-IX")
    ap.add_argument("--all", action="store_true", help="build papers and parts")
    args = ap.parse_args()
    targets = []
    if args.all:
        targets = PAPERS + PARTS
    elif args.parts:
        targets = PARTS
    else:
        targets = PAPERS
    BUILD.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in targets:
        tex = LATEX / f"{name}.tex"
        if not tex.exists():
            raise SystemExit(f"missing source: {tex}")
        cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               f"-outdir={BUILD}", f"{name}.tex"]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=LATEX, check=True)
        src = BUILD / f"{name}.pdf"
        shutil.copy2(src, OUT / f"{name}.pdf")
        print(f"wrote papers/{name}.pdf")
    print(f"done: {len(targets)} documents")


if __name__ == "__main__":
    main()
