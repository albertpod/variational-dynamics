# arXiv Manuscript

`main.tex` is the standalone arXiv preprint manuscript. Compile from the repository root with:

```sh
make paper
```

(or directly with standard `pdflatex main.tex` for arXiv upload, as `main_refs.tex` is pre-generated from `references.bib`). All figures (`figures/factor_graph_architecture.pdf`, `figures/foundations_calibration.pdf`, `figures/gantry_strip.pdf`, `figures/gantry_results.pdf`) and `tables/gantry_results.tex` are built deterministically from `../results/` via `python3 ../tools/make_figures.py`.
