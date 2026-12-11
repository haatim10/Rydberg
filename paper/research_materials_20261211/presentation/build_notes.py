"""Extract the deck's existing speaker notes into a printable companion."""
from pathlib import Path
import re

root = Path(__file__).resolve().parent
source = (root / "research_presentation.md").read_text()
cover = re.search(r"(?ms)^title-speaker-notes: \|\n(.*?)^---\s*$", source)
if cover is None:
    raise ValueError("Missing title speaker notes")
opening = "\n".join(line[2:] if line.startswith("  ") else line
                    for line in cover.group(1).splitlines()).strip()
sections = re.split(r"(?m)^## ", source)[1:]
entries = [("Title and research aim", opening)]
for section in sections:
    title, body = section.split("\n", 1)
    note = re.search(r"(?ms)^::: notes\s*\n(.*?)^:::\s*$", body)
    if note is None:
        raise ValueError(f"Missing notes: {title}")
    entries.append((title.strip(), note.group(1).strip()))

header = """---
title: "Research presentation: explanations"
subtitle: "Speaking notes, definitions and likely questions"
author: "Abdullah Haatim"
date: ""
documentclass: article
papersize: a4
fontsize: 11pt
geometry:
  - margin=22mm
colorlinks: true
---

These notes follow the slide numbers in the accompanying Beamer presentation.
The main slide contains the key point; these pages provide the fuller explanation.

The main talk ends at slide 34. Slides 35--44 are backup material for
questions about derivations, controls, experimental protocols and
additional results.

"""
parts = [header]
for number, (title, note) in enumerate(entries, 1):
    parts.append(f"\n\\newpage\n\n# Slide {number}: {title}\n\n{note}\n")

parts.append(r"""
\newpage

# Source guide

The observation and channel models, noise convention, likelihood and
normalization follow the current manuscript, *Channel Estimation for
Rydberg Arrays With Learned Filtering and Recovery Checks*, especially
the sections “Signal Model” and “How the Receiver Is Tested.”

The focused comparison setup and scoring follow the audited 
comparison records. The diagrams of path components, reference interference
and Rician densities are analytic teaching illustrations. They are not
additional receiver-performance experiments.

The analytic illustration plots have editable vector exports and numeric data
in the source bundle. Their chosen constants and formulas are recorded in
the illustration metadata and generators.

The classical-method slides additionally cite
[Cui, Zeng and Huang, Towards Atomic MIMO Receivers](https://doi.org/10.1109/JSAC.2025.3531528),
[Zhang, Chen and Wei, Phase Retrieval of Spectrally Sparse Signals](https://doi.org/10.1109/ISIT63088.2025.11195637),
and [Xiao et al., URformer](https://arxiv.org/abs/2509.12586).
The ISIT comparison uses the project's documented affine, multiuser adaptation.

The learned-method slides follow the current merged manuscript's ten-stage
estimator, training and complete-receiver sections, checked against the
implemented controller, training protocol and frozen inference policy.
Recovery acceptance concerns fitting likelihood rather than true-channel error.

The results use several distinct evidence sets:

- The focused NMSE and BER figures use the paired six-method
  comparison, including its frozen negative-SNR extension.
- The dictionary-alignment results discussed in the backup notes use
  a separate paired diagnostic with 128 channels.
- The controller ablation uses the earlier 21-input-pilot compact-controller
  study; its models and test are separate from the final receiver.
- The recovery figure uses the final 153-setting reliability study.
- The complete-runtime figure and full-range six-method backup use the
  matched comparison on the original 0--60 dB grid.

- The accuracy/runtime table combines the focused NMSE comparison with
  per-SNR timing summaries. Negative-SNR timing uses a separate two-pass
  check on saved observations with the same frozen estimators.

Exact plotted values, original source hashes, editable vector figures
and plotting scripts accompany the presentation source.
""")
(root / "research_presentation_notes.md").write_text("".join(parts))
print(f"Extracted notes for {len(entries)} slides.")
