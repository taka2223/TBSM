# COMP 690 Final Report (CVPR 2026 LaTeX Template)

This directory contains the LaTeX source, figures, and compiled PDF for the COMP 690 final report:

**One-Step Generation via Characteristic-Function Distribution Matching: Analytic IMQ Kernels and Amortized Field Supervision**  
*Zhixuan Zhou*

## Template Provenance
- Official unmodified CVPR 2026 LaTeX author kit: release `CVPR2026-v1(latex)`, commit `12909ae` (`cvpr.sty`, `ieeenat_fullname.bst`).
- Main content is formatted strictly within the 8-page CVPR limit (excluding References).

## Regenerate Figures and Compile PDF

```sh
# 1. Regenerate figures from repo data/assets (from repository root)
source .venv/tbsm/bin/activate
python report/make_figures.py

# 2. Compile report PDF
cd report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
