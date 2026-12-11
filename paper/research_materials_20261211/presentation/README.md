# Rydberg research presentation

The complete deck contains 44 slides: 34 main slides and 10 backups.
The main talk covers the system, classical and learned methods, training,
recovery, experiments, contributions and limitations.
Backup slides 35--44 cover derivations, control definitions, protocols
and the full-range comparison. Stop the main talk at slide 34.
The style is Pandoc Beamer with
Boadilla, dolphin colors and a 16:9 page.

The revised layout reserves 7 mm side margins and a separate footer area.
Crowded slides have been shortened; full explanations remain in the notes.
The audience PDF is checked for layout overflow and rendered-page boundaries.

## Edit and compile

Edit research_presentation.md. Each level-two heading starts one slide.
The notes blocks are speaking notes and do not appear on the audience slides.

From this folder:

~~~sh
pandoc research_presentation.md --standalone --to beamer --slide-level=2 --pdf-engine=pdflatex --output research_presentation_final.pdf
python3 build_notes.py
pandoc research_presentation_notes.md --standalone --pdf-engine=pdflatex --output research_presentation_speaker_notes_final.pdf
~~~

Pandoc and a working LaTeX installation with Beamer are required.

## Illustrations

The system diagram is reproduced from the current manuscript.
Four figures are analytic teaching illustrations, not performance
experiments. Their vector PDF/SVG files and numerical CSV data
are in assets/. The constants are recorded in illustration_metadata.json.
Seven additional charts replot existing experiment results, with retained
data and provenance in the final_* asset files. The added negative-SNR runtime check reruns frozen receivers on saved
observations. It does not add a new accuracy experiment. The optional plot generators require
NumPy, SciPy and Matplotlib.

## Research scope

The notes distinguish the Rician measurement distribution from a fading
assumption, SNR from RSR normalization, fitting likelihood from true-channel
error, and common observations from common computation budgets.
They also state the continuous-angle and conditioning-screen assumptions.
The learned-method notes distinguish the 39-pilot training construction
from the 30-pilot deployment budget, and the low-SNR adaptive core from
the high-SNR recovery procedure.
The historical controller ablation, final recovery test, latest matched
comparison and dictionary diagnostic are explicitly distinguished.
The runtime figure uses the matched-comparison timing campaign.
The new accuracy/runtime table uses that campaign at nonnegative SNR
and a separate frozen-estimator check at negative SNR. Exact values
and source hashes are retained in the source bundle.
