# Paper 1 independent verification

Read VERIFICATION_REPORT.md, then open all_plots.pdf. Individual plot files are supplied as PDF, SVG and 300-dpi PNG. suggested_replacements.tex contains integration snippets for the nine-page manuscript.

The reproduction folder contains the exact estimator/generator sources, 27,300 per-trial records, paired bound records, software pins and checks. From that folder, install codex_verification/requirements.txt, then run `python -m codex_verification.analyze` and `python -m codex_verification.supplement` to rebuild the analysis without rerunning simulations. See its README for full reruns.

Source fingerprint: `ebfd109a1308ffe3fe43750bf2d34790ca5ad42a1494c0d7b21f6e9449aba117`. Local branch: `codex`, based on `739dba4`.
