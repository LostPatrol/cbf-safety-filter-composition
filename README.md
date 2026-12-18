# Stability under composition of control barrier function filters

For gradient-matched projections the boundary normal rank controls how many filters must be tested together. In the general construction, enabling the full family creates an attracting periodic orbit.

- [Paper PDF](manuscript/PAPER_A_AUTOMATICA.pdf) and [TeX source](manuscript/PAPER_A_AUTOMATICA.tex)
- [Supplement PDF](manuscript/PAPER_A_PROOFS.pdf) and [TeX source](manuscript/PAPER_A_PROOFS.tex)

## Reproduce the checks

Run from the repository root with Python 3.13 and assertions enabled. Use a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python code/certify_planar_bounds.py
python code/certify_planar_k192.py
python code/verify_exact.py
python code/reproduce_paper_a.py --output replay
```

The first two Python scripts separate the uniform bound from the specific K = 192 figure. The last command writes fresh trajectories, diagnostics and figures to `replay/`. Compare the measured and exact return multipliers in `metadata.json` with the [published cycle](results/paper_a/fixed_plant_cycle.pdf).

## Build the PDFs

Use TeX Live with pdfLaTeX.

In [manuscript](manuscript) run

```sh
pdflatex PAPER_A_AUTOMATICA.tex
bibtex PAPER_A_AUTOMATICA
pdflatex PAPER_A_AUTOMATICA.tex
pdflatex PAPER_A_AUTOMATICA.tex

pdflatex PAPER_A_PROOFS.tex
bibtex PAPER_A_PROOFS
pdflatex PAPER_A_PROOFS.tex
pdflatex PAPER_A_PROOFS.tex
```

[Original papers and statements](SOURCES.md)

## Lean checks

From [formal](formal), use Lean 4.36.0 and the pinned Mathlib revision.

```sh
lake exe cache get
lake build
```

The Lean file covers finite cone support, projection and drift identities. The topological argument is in the supplement.
