## What the adaptive controller adds

Separate earlier study: **21 input pilots during training; 30 at test**.

~~~{=latex}
\begin{center}
\includegraphics[width=\linewidth,height=0.54\textheight,keepaspectratio]{assets/final_ablation_controller.pdf}
\end{center}
~~~

Adaptive versus fixed: **1.835 dB gain**, adjusted interval $[1.805,1.871]$ dB.

Rank-selected OptShrink is more accurate here, but much slower.

::: notes
**Main point.** A matched component study supports adapting the filtering
controls beyond learning one fixed schedule. It does not establish that
adaptation beats every classical estimator.

**What to say.** This is a separate earlier experiment, clearly labeled
because its models were trained using 21 input and nine withheld pilots.
They were evaluated using all 30 pilots. It is not an ablation of the
final model trained with 30 input and nine withheld pilots. Do not combine
its scores with the later final-receiver results.

The horizontal axis is mean-setting NMSE in dB. Farther left means less
channel error. The numbers in parentheses are trainable parameter counts.
The plotted values are means; they do not show per-method uncertainty bars.
The reported interval belongs to the paired adaptive-versus-fixed
difference, not to either method's individual mean.

The first arm learns only ten EM relaxation steps and applies no spatial
filter. It is not the untrained EM-GS100 baseline from the main comparison.
The fixed schedule learns gamma, relative tau and beta for each of ten
stages, giving 30 parameters. The adaptive arm uses the 188-parameter
controller already described. The recurrent arm uses a residual-driven
148-parameter LSTM control, matched to the same Rician/Hankel setting.
It is inspired by NA-ALISTA; it is not a reproduction of that published
algorithm. The four learned arms share the same ten-stage measurement
update, initializer, training observations, splits, batch orders, epoch
budget and validation criterion. Their parameter counts and features differ.

The test has 126 primary SNR/reference/path settings and 4,032 fresh
channel draws, in two banks. Two additional stress settings contribute
64 more draws but are excluded from the primary mean. The primary grid
uses SNR from minus 10 to 20 dB, three reference levels, and six path
regimes. Each setting first pools squared channel errors and channel
energies across its draws, then converts the ratio to dB. These dB
scores are weighted equally. Results additionally average the scores
from three fitted models, not an ensemble of their predictions.

The adaptive mean is minus 13.692 dB, versus minus 11.857 for the fixed
schedule, minus 11.725 for the recurrent control and minus 9.773 for
learned EM steps alone. Its gain over the fixed schedule is 1.835 dB,
with adjusted 95 percent paired interval from 1.805 to 1.871 dB.
The corresponding gains are 1.967 dB over the recurrent arm and
3.919 dB over the no-filter arm. These intervals adjust for the three
predeclared learned-control comparisons and are conditional on the
fitted models and training population.

The classical rank-selected OptShrink comparator achieves minus
14.144 dB, 0.452 dB better than the controller. Its mean serial time is
110.559 ms, versus 4.874 ms for the adaptive arm in this historical
timing study. These are mean times from that study, not the final
receiver's p90 measurements. Its classical comparison is descriptive.

**Limits.** The controller is not better in every setting. Its worst
setting loss relative to the fixed schedule is 0.580 dB. The separately
reported nearly noiseless stress case also shows substantial failure
of this earlier adaptive model. That supports studying a fixed schedule
and recovery at high SNR; it is not a reason to hide that stress result.
The experiment does not isolate which of the eight features caused
the gain or prove that the chosen controller architecture is optimal.

**Likely question.** Is the improvement simply from adding more parameters?
This study shows that the chosen adaptive design helps relative to
these matched controls. It does not isolate parameter count from feature
choice and architecture, because those differ across arms.

**Transition.** The next experiment tests the separate recovery addition
on the final receiver, using a different frozen test.

**Sources.** Current merged manuscript, earlier component evidence;
compact-controller experiment, frozen protocol, summary and results,
dated 12 October 2026. The plotted data and source hashes are included
with the editable figure files.
:::

## Recovery at high SNR and weak reference

Final receiver test: **reference 5 dB; recovery eligible above 30 dB**.

~~~{=latex}
\begin{center}
\includegraphics[width=\linewidth,height=0.51\textheight,keepaspectratio]{assets/final_recovery_weak_reference.pdf}
\end{center}
~~~

**3.232 dB gain** in 24 target settings; **0.507 dB** over all 153 settings.

Observed BER is unchanged versus the previous hybrid.

::: notes
**Main point.** The recovery wrapper improves channel estimation in
the selected high-SNR, weak-reference region. It is separate from the
adaptive core's low-SNR contribution.

**What to say.** This plot uses the frozen final receiver test, not the
historical controller study on the preceding slide. Reference strength
is fixed at 5 dB. The x-axis is SNR and the y-axis is channel NMSE in dB.
Lower is better. Each point averages the three path-setting dB scores;
learned methods also average scores from three fitted models. The
models' channel predictions are not ensembled.

The gray curve is the previous hybrid receiver, including its existing
schedule selection and refinement policy. The blue curve adds the new
residual-triggered recovery wrapper. Their difference is the cleanest
comparison of the added recovery mechanism. The green curve uses
algebraic initialization followed by twenty EM updates as a standalone
classical pipeline. It helps assess whether accurate high-SNR recovery
requires learning.

Above 30 dB in this reference bin, the receiver tests the maximum
noise-scaled antenna residual. If it exceeds two, it tries the algebraic
initializer followed by twenty exact EM updates. It retains the
alternative only if it is valid and its mean fitting Rician NLL
improves by more than the fixed numerical tolerance. No true channel
or new online pilots enter this decision.

The target region contains eight SNR values above 30 dB, crossed with
three path cases: 24 settings. Across these settings, mean NMSE is
minus 48.644 dB for the complete receiver and minus 45.411 dB for the
previous hybrid. The gain is 3.232 dB with a descriptive interval of
2.249 to 3.966 dB. Algebraic plus EM20 reaches minus 48.457 dB here,
only 0.187 dB worse than the complete receiver. Thus learning is not
needed for strong recovery in this particular high-SNR region.

Across all 153 settings, the gain over the previous hybrid is
0.507 dB, with adjusted interval from 0.338 to 0.652 dB. This global
score gives equal weight to each setting and includes many high-SNR
settings; it is not a deployment-weighted average. There are 1,152
independent channel draws, reused across SNR to form 19,584 cases.
The target subset has 384 independent draws reused across its eight
SNR values. The three training runs share the test draws.

The check triggers in about 26.7 to 27.0 percent of target cases
across training runs. Every triggered alternative is accepted in this
test, and none has an invalid algebraic design. Fifteen setting means
improve versus the previous hybrid, the others are equal, and none
is worse. Individual channel errors can still worsen despite a better
fitting likelihood.

Both receivers have zero observed bit errors in the target region and
the same overall observed BER, 0.522496 percent. A channel-error
improvement therefore does not demonstrate a BER improvement here.
It also does not imply that the true population BER is zero.

**Selection and confirmation.** Twelve residual/threshold/refinement
candidates were screened on separate development data. Only the
selected maximum-residual, threshold-two, twenty-step rule was checked
on independent confirmation data before the final test. The one-sided
95 percent lower bound on withheld-loss improvement was 0.1987.
This confirms the new recovery addition under that protocol. An earlier
confirmation of the inherited extra-EM policy failed; this new result
does not retroactively validate all inherited design choices.

**Likely question.** Why not use algebraic plus EM20 everywhere?
It is excellent in this high-SNR target region but its full-grid BER
is 0.835676 percent, compared with 0.522496 percent for the complete
receiver. The results support using different components in different
regions. The algebraic implementation also needs amplitude-varying
pilots and a valid rank-15 intensity design.

**Transition.** We now examine the communication errors and complete
processing cost rather than judging the receiver by channel error alone.

**Sources.** Current merged manuscript, final-test protocol, recovery
results and tables; frozen reliability figure values, table values
and independent validation records. Plot files preserve the numerical
data and source hashes.
:::
