## Bit error rate with the same detector

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.66\textheight,keepaspectratio]{assets/final_ber_comparison.pdf}
\end{center}
\vspace{-0.5em}
~~~

**Sparse EM remains better on average in this noisy range.**

~~~{=latex}
{\scriptsize Same data and detector; averages over three path regimes.
The complete learned receiver uses its adaptive core here.}
~~~

::: notes
**Main point.** Channel-estimation accuracy is useful only insofar as it
supports the intended application. BER checks the effect on decoded data.

**What to say.** The horizontal axis is SNR, from minus ten to fifteen dB.
The vertical axis is the fraction of decoded bits that are wrong, on a
logarithmic scale. Lower is better. For example, $10^{-2}$ means one
percent of bits are wrong, and $10^{-3}$ means one bit in a thousand.
The three panels use reference-to-signal ratios of 5, 12 and 20 dB.

Each point averages the three path regimes: two paths, four paths and
independent three-to-seven paths per user. There are 128 channel anchors
per reference/path group. Learned-family scores average three separately
fitted models; their predictions are never combined into an ensemble.
The same anchors are reused across SNR after changing the noise scale.
The negative-SNR measurements are a separately frozen extension.

Every estimate is passed to the same joint Rician detector, with the same
data observations and independent data noise relative to the fitting
pilots. There are three QPSK users. Testing all 64 joint symbol vectors
gives 384 bits per channel case. The detector searches these candidate
vectors and chooses the one that best explains the measured magnitudes
under the estimated channel. These uncoded experiments do not include
a channel code, retransmission protocol or complete communication link.

**Numerical reading.** At 0 dB, averaging equally over references and
path regimes, observed BER is 7.77% for the learned receiver, 7.25% for
Sparse EM, 8.62% for HS-GS, 12.09% for EM-GS, 9.79% for adapted GDAP
and 9.85% for adapted Fast GDAP. At 15 dB, the corresponding learned
and sparse values are 0.0193% and 0.0208%. These are descriptive point
estimates; a small apparent difference is not by itself a significant gain.

The ordering changes with SNR and reference. Across this displayed grid,
Sparse EM has lower average BER than the learned receiver. The unweighted
average over the six SNRs is dominated by the extremely noisy cases and
is not a deployment-weighted error rate. Use the curves to discuss the
operating conditions rather than quoting one universal ranking.

**Connection to NMSE.** A channel estimate can change substantially without
crossing a detector decision boundary. Conversely, a small error in a
particularly important direction can change a decoded symbol. Therefore,
lower average channel error need not give proportionally lower BER.

The complete learned receiver equals the adaptive core throughout this
plot. No high-SNR recovery is active, so this figure cannot establish
a recovery benefit. In the separate full 153-setting manuscript study,
the proposed and previous hybrid receivers both have observed BER
0.522496%, while Sparse EM has 0.489159%. The manuscript therefore makes
no proven BER-gain claim over the previous receiver. Those full-grid
percentages should not be confused with this minus-ten-to-fifteen-dB plot.

**Likely question.** Does a point near zero prove error-free communication?
No. A finite simulation only counts the errors observed. All points in
this focused plot are positive; full-range plots omit zero-count points
from logarithmic axes. Zero observed errors would not prove zero true BER.

**Sources.** Audited November 2 learned-receiver comparison, plotted BER
values and protocol; current merged manuscript, Fair Comparisons and BER,
and Final Channel Error and BER. The compact chart replots existing
measurements and adds no simulation or fitted smoothing.
:::

## Complete online estimation time

~~~{=latex}
{\scriptsize November 2 benchmark: 153 settings, SNR 0--60 dB.
Slower p90 from two timing runs; one CPU thread.}
\begin{center}
\includegraphics[width=\textwidth,height=0.64\textheight,keepaspectratio]{assets/final_runtime_comparison.pdf}
\end{center}
\vspace{-0.5em}
~~~

**Rank search is included; offline training and BER decoding are excluded.**

::: notes
**Main point.** Compare the complete online work needed for one channel
block, rather than timing only the most favorable iteration.

**What to say.** Each bar reports the slower 90th-percentile time from
two separate timing runs in the November 2 comparison. The horizontal
axis is logarithmic: moving from 5 to 50 milliseconds is a tenfold
increase. The printed values give the exact scale in milliseconds.
These times cover the original 153-setting grid from 0 to 60 dB, not
only the negative-SNR plot shown on the preceding slide.

The complete learned receiver takes 4.46 ms at p90, compared with
5.20 ms for EM-GS and 5.58 ms for Sparse EM. The selected-rank methods
take about 125--127 ms: 125.00 ms for adapted GDAP, 125.79 ms for
adapted Fast GDAP and 127.03 ms for one-sweep HS-GS.

The large gap has an identifiable cost component: each rank-based method
tests sixteen ranks using twenty-five fitting iterations per candidate,
then restarts and performs one hundred final updates. Timing includes
that selection, likelihood evaluation and refit. It is not a comparison
of a single Hankel operation against a single neural-network evaluation.
HS-GS uses one Hankel sweep per update in this matched control.
The learned receiver and Sparse EM retain their own frozen schedules
and solver budgets, so the methods share information but not identical
amounts or types of computation.

Both windows use complete single-block calls on one CPU thread in
double precision. The clock includes initialization, spatial filtering,
matrix solves, decision checks and triggered refinement or recovery.
It excludes training, model loading, data generation, preloaded constants
and BER decoding. In each window, three timing anchors are used per
setting: 459 calls for a classical method. Pooling three separate frozen
fits gives 1,377 learned-family calls, but each call runs one model.

**Limits of p90.** A p90 value is not a deadline met by every call. The
learned receiver's largest observed time in these two windows is
16.20 ms, despite its 4.46 ms reported p90. Scheduling noise and the
implementation environment can affect timings. The result supports an
empirical cost comparison of these complete pipelines; it is not a
hardware-independent complexity theorem or a real-time guarantee.

The manuscript's original timing experiment reported 7.254 ms for the
same complete receiver in its slower run, versus 14.690 ms for the
earlier full repair. Those values come from different timing windows.
They are not mixed into this chart. The manuscript required p90 at most
10.74 ms in both full-grid and target-range checks, and explicitly
distinguished that condition from a per-call deadline.

**Offline versus online.** Training the controller is an additional
offline cost. The displayed runtime assumes a trained model is already
loaded. This amortized cost can matter when a model must be retrained
frequently; the plot alone does not quantify the overall lifecycle cost.

**Likely question.** Why is Fast GDAP not faster here?
The label refers to an algorithmic acceleration strategy, not a
guarantee for every complete implementation. At this small matrix size,
rank selection and other overhead can dominate, and the extra tangent
projection has its own cost. The measured full-pipeline values are
close; we should report them without promising an asymptotic speedup
at this operating point.

**Sources.** November 2 matched GDAP comparison: frozen protocol,
complete-call timing audit, two timing windows and accuracy/runtime
table. The manuscript timing numbers are from its separate final
comparison table and Runtime and Remaining Limits section.
:::
