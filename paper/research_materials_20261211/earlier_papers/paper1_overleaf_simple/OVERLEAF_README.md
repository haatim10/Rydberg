# Overleaf upload package

Upload `haatim_hsgs_letter.tex` and the complete `fig` folder to one Overleaf project. Keep the folder name `fig` unchanged because the manuscript uses paths such as `fig/ULA.pdf`.

The package contains only the figures referenced by the manuscript:

1. `ULA.pdf` — receiver and measurement model.
2. `figure2_performance_array.pdf` — main NMSE and array-size results.
3. `figure3_matched.pdf` — matched effective-rank experiment.

Compile with pdfLaTeX using the IEEEtran document class. The supplied source compiles locally without unresolved citations or cross-references and produces a seven-page PDF.

The path-count, alternative-distribution, and projection-placement results remain in the text, but their separate plots were removed to keep the paper focused. The abstract is qualitative and uses plain language; it contains no numerical results.
