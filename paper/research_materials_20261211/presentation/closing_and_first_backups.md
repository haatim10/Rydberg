## Contributions of this work

1. **Structured Rician estimation:** HS-GS combines the exact measurement update with grid-free Hankel filtering and pilot-based rank selection.
2. **Compact learned filtering:** an observation-trained controller adapts $\tau$ and $\beta$ within ten estimation stages.
3. **Complete receiver and evaluation:** fixed high-SNR scheduling, selective algebraic recovery, and comparisons of NMSE, BER and total runtime.

The contribution is the **specific receiver design and its measured behavior**.

::: notes
**Main point.** State what was developed without claiming ownership of the
general mathematical ingredients.

**What to say.** My research develops structured estimation for the referenced
Rydberg magnitude model. The classical HS-GS method combines exact Rician
phase averaging with the spatial low-rank structure of a multipath channel.
Its rank is selected from pilots rather than supplied from the true channel.
This is the classical foundation of the study.

The central learned component is a small controller that selects a
scale-normalized threshold and a mixing strength from observable features.
It preserves the analytical Rician measurement update. It is trained to
predict withheld magnitudes, with no true-channel matrix in its training loss.
The adaptive estimator has 188 parameters; the additional fixed schedule
has 30. These counts exclude stored policy tables.

The complete design uses different components where they have measured
advantages. At ordinary SNR it returns the adaptive estimate. At higher
SNR it uses a stored schedule and selected refinement. A residual check
can try an algebraic alternative and accept it by fitting likelihood.
The final recovery study measures the additional benefit of that wrapper.

The evaluation is also part of the research: shared observations,
separate algorithm budgets, paired diagnostic tests, decoding with the
same detector, and complete online timing. These expose strengths and
weaknesses that a single average curve would conceal.

**Novelty boundary.** EM, Bessel-ratio phase averaging, low-rank Hankel
filtering, sparse regularization, unrolling, withheld-measurement training
and algebraic phase retrieval all have precedents. Cui and colleagues
also discuss known-pilot channel estimation. The defensible claim is
the particular controller, receiver integration and evidence for this
model, not the first use of any one ingredient.

**Likely question.** Is Sparse EM another proposed novel algorithm?
It is an adapted comparator implemented for the same model. Its general
sparse-EM principle is not claimed as a new contribution. Its strong
results help establish when each structural preference is useful.

**Sources.** Current merged manuscript, Introduction, measurement and
filtering sections, complete receiver and results; the matched ISIT
comparison protocol. Prior-work references are listed in the notes for
slide 12.
:::

## Limitations and next tests

- **Calibration:** known reference phase and correct noise variance.
- **Model:** narrowband linear-array simulations with conditioning screens.
- **Validation:** independent confirmation covers the new recovery rule.
- **Next tests:** calibration errors, broader channel geometries, coded links and hardware measurements.

Accuracy, BER and computation favor different methods and operating regions.

::: notes
**Main point.** The evidence supports a defined operating model, with
several important open questions.

**What to say.** The estimator receives a correctly calibrated complex
reference and noise variance. If either is wrong, both the Rician fitting
rule and the learned features can be wrong. Earlier diagnostic studies
showed sensitivity to such errors; the final complete receiver has not
been established as robust to them.

The channel is narrowband and constant over the pilot/data block. The
array is uniform, linear and half-wavelength spaced. The simulator
screens nearly coincident paths and poorly conditioned designs.
Consequently, these experiments do not cover every difficult multipath
configuration, other array shapes, wideband delays or moving channels.
They also do not simulate atomic dynamics and optical readout.

The new recovery check was selected and independently confirmed before
the final test. This confirmation does not validate every inherited
refinement choice. Earlier proposed nonzero EM tails failed their own
confirmation; the later recovery study explicitly uses a frozen
exploratory incumbent. That history is retained in the manuscript.

Neither lower fitting likelihood nor a filter norm bound guarantees
lower channel NMSE or BER. The complete receiver does not dominate all
methods. Sparse EM remains strong in noisy operation, and hard Hankel
methods can give lower NMSE at greater online cost. A percentile timing
target is also different from a deadline satisfied on every call.

**Future work.** First test controlled reference-phase and variance
errors. Then test more varied propagation and array geometries, followed
by realistic coded links and calibrated hardware measurements. These
would address concrete gaps in the present evidence.

**Likely question.** Is this a demonstrated hardware receiver?
The present evidence is algorithmic simulation under an effective
magnitude model. Hardware validation remains future work.

**Sources.** Current manuscript, Signal Model, Runtime and Remaining
Limits; reliability supplement, development sequence and confirmation.
:::

## Conclusion

**Problem:** estimate a complex multiuser channel from noisy magnitudes.

**Approach:** exact Rician updates, spatial filtering, a compact learned controller and selective classical recovery.

**Evidence:** filtering choices depend on the regime; recovery improves targeted high-SNR channel error; complete runtime matters.

**Takeaway:** combine learned and classical estimation according to what the measurements and experiments support.

::: notes
**Main point.** End with one coherent research message, then invite
questions without opening a new technical topic.

**Suggested closing.** We started with a receiver that observes only
noisy magnitudes. The known pilots and reference allow us to formulate
channel estimation, while the propagation geometry supplies useful
spatial structure. My work investigates how much of that structure to
impose, how to adapt its strength without true-channel training labels,
and how to recover from selected failures with a classical alternative.

The results show useful gains, but they also show that a single method
does not win every metric. Sparse EM is competitive in the noisy region.
Hard Hankel filtering can give strong channel accuracy but includes an
online rank search. The compact learned receiver provides another
accuracy/computation choice. Its recovery wrapper improves the targeted
weak-reference high-SNR region by 3.232 dB over the previous hybrid in
the final recovery test, while observed BER remains unchanged.

The conclusion is therefore a specific structured receiver with measured
benefits and explicit limits. It is not a claim that learning replaces
classical estimation or that every ingredient is new.

**Closing sentence.** The main contribution is learning how strongly to
use channel structure inside the exact measurement model, and combining
that estimator with observable recovery checks.

Stop the main talk here. Slides 35 onward are backup material for
questions about derivations, training, comparisons and experimental scope.
Use the relevant backup directly rather than presenting the appendix
sequentially.

**Sources.** Current manuscript and the distinct comparison studies
identified on slides 24--31.
:::

## Backup: the Rician EM derivation

Write the missing field as $Y=z e^{j\phi}$ and let $m=[GS+B]_{np}$.
$$
p(\phi\mid z,m)=
\frac{\exp[\kappa\cos(\phi-\arg m)]}{2\pi I_0(\kappa)},
\qquad \kappa=\frac{2z|m|}{v}.
$$
$$
\mathbb E[Y\mid z,m]
=z\frac{I_1(\kappa)}{I_0(\kappa)}e^{j\arg m}.
$$

The M-step fits this conditional mean:
$$
\min_G\|Q-GS-B\|_F^2
\quad\Longrightarrow\quad
G_{\rm EM}=(Q-B)S^H(SS^H)^{-1}.
$$

::: notes
**Main point.** The Bessel ratio follows from averaging the missing
phase under the complex Gaussian field model.

**Derivation.** A field sample Y has density proportional to
exp of minus the squared distance from m divided by v. Conditional on
its measured radius z, write Y as z times exp of j phi. Expanding that
squared distance leaves a phase-dependent term
$(2z|m|/v)\cos(\phi-\arg m)$. Normalizing it around the circle gives the
displayed von Mises density.

The circular mean of exp of j phi is
$(I_1(\kappa)/I_0(\kappa))e^{j\arg m}$. Multiplying by z gives the
conditional mean of the complex field. At small concentration, possible
phases are spread around the circle, and their average is contracted.
At large concentration, the ratio approaches one.
At m equal to zero, the posterior phase is uniform and Q is zero.
This avoids defining a direction by dividing by zero.

For the M-step, the conditional expected complete-data squared error
equals the squared error to Q plus a term independent of the new G.
Differentiating the remaining least-squares objective gives the normal
equations and the displayed channel solve, provided S has full row rank.
The implementation solves the linear system rather than explicitly
forming a numerical inverse.

The pure exact EM update decreases its fitting objective under its usual
conditions. Adding spatial filtering changes the iteration, so that
property cannot be transferred automatically to the filtered receiver.

**Likely question.** Does EM recover the actual phase at each step?
It computes a conditional mean under the current channel estimate.
That is an uncertainty-weighted estimate of the field, not access to the
unobserved physical phase.

**Sources.** Current manuscript, Exact EM Update; Cui, Zeng and Huang,
Towards Atomic MIMO Receivers. The displayed posterior follows directly
from the stated complex Gaussian density.
:::

## Backup: why a few paths imply low Hankel rank

For $g_n=\sum_{\ell=1}^{L}\alpha_\ell e^{-jn\omega_\ell}$, define
$$
a_d(\omega)=[1,e^{-j\omega},\ldots,e^{-j(d-1)\omega}]^T.
$$
Then
$$
\mathcal H(g)=\sum_{\ell=1}^{L}
\alpha_\ell a_m(\omega_\ell)a_q(\omega_\ell)^T,
\qquad
\operatorname{rank}\mathcal H(g)\le\min(L,m,q).
$$

- Each path contributes one outer product.
- Antidiagonal averaging converts the filtered matrix back to a channel.
- Finite truncation/averaging need not produce an exactly rank-$r$ Hankel matrix.

::: notes
**Main point.** Low rank comes from a sum of exponential spatial patterns;
an angle grid is not required.

**Derivation.** The element at row i, column j of the Hankel lift is
$g_{i+j}$. A path contributes
$\alpha_\ell e^{-ji\omega_\ell}e^{-jj\omega_\ell}$.
This is precisely one outer product of the two vectors in the equation.
The transpose is an ordinary transpose, not a conjugate transpose.
Summing L rank-one matrices yields rank at most L; matrix dimensions
also limit rank to m or q.

Here $\omega_\ell=\pi\sin\theta_\ell$ for the half-wavelength array.
Continuous angles are allowed. Distinct well-resolved spatial frequencies
can give the full expected rank, but nearly coincident angles and weak
path gains can make the singular spectrum poorly conditioned.

For antidiagonal index n, let $w_n$ be the number of entries with i+j=n.
The inverse mapping is
$$
[\mathcal H^\dagger(X)]_n=
\frac{1}{w_n}\sum_{i+j=n}X_{ij}.
$$
The average is the least-squares constant value for that antidiagonal.
In particular, $\mathcal H^\dagger\mathcal H(g)=g$.

Rank truncation makes a general matrix low rank. Antidiagonal averaging
makes it Hankel again, but can increase its rank. Alternating the two
operations for a finite number of sweeps is a filtering procedure,
not an exact projection onto their intersection. It also supplies no
general guarantee of lower nonlinear channel-estimation error.

**Likely question.** Is the rank always the number of paths?
It is bounded by the path count and matrix dimensions. Degeneracy,
weak gains and noise affect the useful numerical rank. The receiver
therefore selects a filtering rank from pilots.

**Sources.** Current manuscript, Hard and Smooth Hankel Filters;
the classical Hankel/Vandermonde factorization.
:::
