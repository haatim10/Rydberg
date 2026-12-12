# IEEE letter analysis and drafts

Read the [one-page analysis sample](previews/rydberg_letter_analysis_sample.pdf) or the [full supporting proofs](previews/rydberg_letter_convergence_analysis.pdf). The [short LaTeX section](letter_insert.tex) is the version intended for insertion in a letter.

The descent result applies to the relaxed EM update. The EM and Hankel stages together satisfy a boundedness result. Convergence of the complete filtered receiver remains open. The complexity count covers dense inference and identifies the additional work when a recovery path runs.

| Material | File |
| --- | --- |
| Extended derivations | [Analysis note](analysis_note.tex) |
| Numerical check of stage losses | [Diagnostic script](run_convergence.py) and [saved measurements](convergence_diagnostic.json) |
| November letter draft | [Layout preview and LaTeX on the analysis branch](https://github.com/haatim10/Rydberg/tree/paper/convergence-complexity/paper/letter_analysis/draft_sections/layout_fixed) |
| Later edits and OptShrink comparison | [Table and revised sections](draft_sections/table_i), [revision plan](draft_sections/spl_revision_plan_after_optshrink.txt) |
| Earlier papers and presentation | [Research materials on the analysis branch](https://github.com/haatim10/Rydberg/tree/paper/convergence-complexity/paper/research_materials_20261211) |

To build the standalone section, compile `ieee_sample.tex` with pdfLaTeX, BibTeX and two more pdfLaTeX passes. The draft and revision plan are working documents. The study results use the individual protocols linked on the [experiments branch](https://github.com/haatim10/Rydberg/tree/study/affine-gdap-comparison/docs/followups_20261211).
