---
title: "Structured Rician Channel Estimation for Rydberg Arrays"
subtitle: "Spatial structure, learned filtering, and recovery"
author: "Abdullah Haatim"
date: ""

documentclass: beamer
theme: Boadilla
colortheme: dolphin
aspectratio: 169
fontsize: 11pt
navigation: empty
section-titles: false

header-includes:
  - |
    ```{=latex}
    \setbeamertemplate{navigation symbols}{}
    \setbeamersize{text margin left=7mm,text margin right=7mm}
    \setbeamertemplate{footline}{%
      \leavevmode\hbox{%
        \begin{beamercolorbox}[wd=\paperwidth,ht=7mm,dp=2.5mm,rightskip=5mm]{normal text}
        \hfill\usebeamerfont{page number in head/foot}\insertframenumber\,/\,\inserttotalframenumber
        \end{beamercolorbox}}}
    ```

title-speaker-notes: |
  In this work, I study how to estimate a complex wireless channel
  from noisy magnitude measurements at a Rydberg array. The key
  opportunity is that channels with a small number of propagation
  paths have spatial structure. I investigate how to incorporate
  that structure into Rician channel estimation, how to adapt the
  filtering without true-channel training labels, and how recovery
  checks can address selected failure cases. I evaluate the resulting
  receiver through channel-estimation error, bit-error rate, and
  computation, and compare where each structural approach helps.
---

## Rydberg array measurements

```{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.60\textheight,keepaspectratio]{assets/system_model.pdf}
\end{center}
\vspace{-0.4em}
```

**Goal:** Recover the complex channel from noisy magnitude measurements.

```{=latex}
\vspace{0.25em}
{\scriptsize Effective observation model. Atomic dynamics and optical readout are not simulated.}
```

::: notes
Start at the left of the diagram. Several users transmit known pilot
signals. A pilot is a signal whose transmitted value is known to the
receiver, so it provides a reference for learning what the propagation
channel does to a signal.

The unknown channel changes both amplitude and phase. Amplitude describes
the signal's strength. Phase describes its position within an oscillation.
We represent these two quantities together with a complex number. Each
user has a channel coefficient to each array element.

The array contains spatially separated Rydberg sensing elements. The
diagram shows the physical context, including vapour cells and optical
readout. Our experiments start from an effective magnitude-measurement
model; they do not simulate the atomic or optical dynamics.

A known reference field combines with the received field before magnitude
measurement. Its interference with the received signal depends on their
relative phase. Therefore, the measured magnitudes can contain information
about channel phase even though the receiver does not directly observe
the complex field. The reference helps recovery; it does not guarantee a
unique solution for every pilot design.

Noise enters before the magnitude operation. The receiver observes the
magnitude of the combined signal, reference and noise. Recovering the
channel therefore involves a nonlinear estimation problem.

The goal is to estimate the complex channel, which can then support
detection of the users' data. My work concerns the channel estimator on
the right and how we exploit spatial structure inside it.

Terms on the diagram: K is the number of users, N is the number of array
elements, and P is the number of pilot observations per element. ULA means
uniform linear array: equally spaced elements along a line. Here the
spacing is half a wavelength. LO denotes the local reference field.
The following slides explain pilots, define the observation equation,
and show where the propagation paths enter the channel.

Likely question: Does a magnitude measurement discard all phase
information? Answer: It does not directly report phase, but interference
with a known reference can encode relative phase in the magnitude across
known pilots. Recoverability still depends on the measurement design.

Source: Current merged manuscript, Signal Model section and Figure 1.
The system diagram is reproduced from that manuscript.
:::

## Pilot symbols and channel estimation

A **pilot symbol** is a known complex value transmitted to probe the channel.

| Stage | Known at the receiver | Quantity to recover |
|:---|:---|:---|
| Pilot transmission | Pilot symbols and reference | Complex channel $G$ |
| Data transmission | Estimated channel and reference | Transmitted data symbols |

- Each user sends a sequence of $P$ pilot symbols.
- Propagation changes amplitude and phase and mixes the users' signals.
- The channel is assumed stable over the pilot and data block.

Pilots probe $G$. The known reference $B$ is added at the receiver.

::: notes
**Main point.** Pilots let us learn how propagation changes signals before
we try to decode unknown data.

**What to say.** A symbol is one complex transmitted value. Its magnitude
sets an amplitude and its argument sets a phase. A pilot symbol is a
symbol whose value is already known to the receiver. The receiver can
therefore compare a known input with its observed outcome and infer the
channel. In the simulations, pilot values are drawn from a complex Gaussian
distribution, but the realized pilot matrix is available to every estimator.

During the pilot stage, the transmitted symbols are known and the channel
is unknown. During the data stage, the detector uses the estimated channel
to infer the unknown transmitted symbols. Pilot transmission consumes time
and energy, so obtaining useful estimates from a limited pilot budget
matters.

There are K users. Each transmits P pilot values, giving a K-by-P matrix S.
At one pilot time, all K users contribute to the received field. Different
known pilot sequences provide different constraints on their channel
coefficients. We do not assume that the random pilot matrix is exactly
orthogonal. The implementation screens its conditioning.

The pilot and reference are both known, but they enter at different points.
The pilots travel through the unknown wireless channel. The reference B
is a calibrated field added at the receiver, with a known complex value.

**Terms.** Amplitude is signal strength. Phase describes position in an
oscillation. A complex channel coefficient represents both effects.
The block model assumes the channel remains constant during the observations
and the associated data test.

**Likely question.** Are the pilot symbols extra payload data?
No. Their values are already known and are used for estimation. Payload
symbols carry the unknown message.

**Transition.** We can now write the pilot observations as one matrix equation.

**Source.** Current manuscript, Signal Model and How the Receiver Is Tested.
:::

## The observation model

$$
\boxed{Z=|GS+B+W|}
\qquad
z_{np}=\left|\sum_{k=1}^{K}g_{nk}s_{kp}+b_{np}+w_{np}\right|.
$$

| Symbol | Dimensions | Meaning | Available? |
|:---|:---|:---|:---|
| $G$ | $N\times K$ | Complex channel | Unknown |
| $S$ | $K\times P$ | Pilot symbols | Known |
| $B$ | $N\times P$ | Reference field | Known |
| $W$ | $N\times P$ | Complex noise | Variance known |
| $Z$ | $N\times P$ | Measured magnitudes | Observed |

$N=32$, $K=3$, $P=30$: **96 complex channel entries and 960 real measurements.**

::: notes
**Main point.** The receiver observes the magnitude of a sum of complex
fields, not the complex sum itself.

**What to say.** N counts array elements, K counts users, and P counts
pilot intervals. G has one coefficient for each element-user pair.
Multiplying G by S gives the superposed noiseless user fields at all
elements and pilot times. B adds the known reference. W adds complex noise.
Finally, the absolute value takes the magnitude of each resulting entry.

For one array element n and one pilot time p, we first sum g_nk times s_kp
over all users. Then we add the local reference and that sample's noise.
Only then do we take the magnitude. Magnitudes of individual user signals
are not added separately: the complex fields interfere before measurement.

With 32 elements and three users, G contains 96 complex entries. With
30 pilot times, Z contains 960 nonnegative real measurements. The
spatial model relates channel entries, so these 96 entries need not
represent 96 independent physical path parameters.

The noise realization W is unavailable. The receiver knows its variance v.
All compared estimators receive the same measured Z, pilots S, reference B
and noise variance. They do not receive the true G.

**Terms.** A matrix is an organized collection of numbers. Each column
of G describes one user's channel across the array. Each column of S
describes the users' symbols at one pilot time. A complex number has real
and imaginary parts and can equivalently be described by magnitude and phase.

**Likely question.** Do more measurements than unknown entries guarantee
recovery? No. The equations are nonlinear, and measurement design and
conditioning matter. Counting measurements alone is not an identifiability
or convergence proof.

**Transition.** The next question is what physical structure the channel
matrix G has.

**Source.** Current manuscript, Signal Model, observation equation.
:::

## Propagation paths form the channel

$$
g_{nk}=\sum_{\ell=1}^{L_k}
\alpha_{\ell k}e^{-j\pi n\sin\theta_{\ell k}},
\qquad n=0,\ldots,N-1.
$$

::: columns
:::: {.column width="45%"}
- $L_k$: paths from user $k$.
- $\alpha_{\ell k}$: path amplitude and phase.
- $\theta_{\ell k}$: arrival angle.

Half-wavelength spacing gives each path a regular phase progression.

**A few paths create related channel values across the array.**
::::
:::: {.column width="53%"}
~~~{=latex}
\centering\includegraphics[width=\linewidth,height=0.54\textheight,keepaspectratio]{assets/multipath_components.pdf}
\par{\scriptsize Illustration: two chosen paths; real components shown.}
~~~
::::
:::

::: notes
**Main point.** The propagation paths are inside the channel G. Each
channel coefficient is the sum of the paths' contributions.

**What to say.** A transmitted signal can reach the receiver along different
routes, for example through a direct route and reflections. A path has a
complex gain alpha and an arrival angle theta. Copies of the same transmitted
symbol add at each array element.

Our model is a narrowband plane-wave model for a uniform linear array:
equally spaced elements along a line. The spacing is half the wavelength.
One arriving plane wave reaches successive elements with a predictable
phase difference. That is the exponential term in the equation.
The sign follows the paper's steering-vector convention.

The graph shows the real components of two illustrative paths and their
sum across 32 elements. The chosen angles are minus eight and fourteen
degrees. These are teaching values, not an additional receiver experiment.
The imaginary components add in the same way. Negative values on the graph
are negative real components, not negative power.

Different paths do not create extra users or extra pilot symbols.
With three users and four paths per user, there are still three user
channels. Each one sums four path contributions. The diagram on slide 2
compresses these routes into one arrow per user.

The angles are continuous and are not snapped to a dictionary grid.
We estimate G without being supplied the true arrival angles or path counts.
Because a few paths produce a sum of a few spatial exponentials, channel
entries across the array have structure. Later we express this through a
low-rank Hankel matrix and use it for filtering.

**Likely question.** Does the receiver explicitly estimate every path?
The methods studied here primarily estimate the combined channel. Path
structure supplies a useful constraint without requiring separate output
estimates of every physical path.

**Transition.** Spatial structure helps, but we still need to explain how
magnitude observations contain phase information.

**Source.** Current manuscript, Signal Model, multipath channel equation.
Plot: analytic evaluation of that equation using two stated illustrative paths.
:::

## The known reference supplies phase information

::: columns
:::: {.column width="46%"}
Let $u$ be the received user field and $b$ the known reference.

$$
\begin{aligned}
|u+b|^2
&=|u|^2+|b|^2\\
&\quad+2|u||b|\cos\phi,
\end{aligned}
$$

where $\phi=\arg u-\arg b$.

Different known pilots provide different interference constraints.
::::
:::: {.column width="52%"}
~~~{=latex}
\includegraphics[width=\linewidth]{assets/reference_interference.pdf}
\par{\scriptsize Noiseless illustration: unit signal and reference amplitudes.}
~~~
::::
:::

**Recovery still depends on the pilot/reference design and conditioning.**

::: notes
**Main point.** A known reference converts relative phase into a change
in measured magnitude through interference.

**What to say.** First ignore noise and call the received user field u.
Without a reference, changing the phase of u leaves its magnitude unchanged.
With a fixed known reference b, the two fields add. Their squared magnitude
contains a cross term proportional to the cosine of their relative phase.

The graph holds the signal amplitude at one. The dashed curve has no
reference, so every signal phase produces the same measured magnitude.
The solid curve adds a unit reference. Equal phases reinforce, giving
magnitude two. Opposite phases cancel, giving magnitude zero. Intermediate
phases give intermediate magnitudes.

This single curve is symmetric: one magnitude does not generally determine
one unique phase. Known pilot values change the combinations of channel
coefficients that interfere with the reference. Recovery uses the complete
set of observations, not just one scalar measurement.

Without B, multiplying G by a common unit-modulus phase factor leaves
every entry of |GS| unchanged. A calibrated reference anchors the phase
convention. If the reference's phase were unknown, absolute channel phase
would remain ambiguous.

**Terms.** Interference means complex fields add before their magnitude is
measured. Constructive interference increases magnitude; destructive
interference reduces it. Phi here is a relative signal phase, not the
arrival angle theta on the previous slide.

**Likely question.** Does a known reference guarantee a unique channel?
No. Pilot design and conditioning still matter. The paper's local
Jacobian condition concerns local recovery of an unrestricted channel
row. Its necessary count P at least 2K is not a universal guarantee,
a convergence result, or a universal bound for all structured models.

**Transition.** We now add noise at the correct point: before magnitude.

**Source.** Current manuscript, Signal Model, phase ambiguity and local
recoverability discussion. Plot: the displayed noiseless interference identity.
:::

## Gaussian field noise gives Rician magnitudes

::: columns
:::: {.column width="46%"}
$$
w=w_{\mathrm R}+jw_{\mathrm I},
\qquad w\sim\mathcal{CN}(0,v).
$$

Independent components:
$$
w_{\mathrm R},w_{\mathrm I}
\sim\mathcal N(0,v/2).
$$

$$
z=|\mu+w|,
\qquad \mu=[GS+B]_{np}.
$$

Here $v=\mathbb E|w|^2$ is total complex-noise power.
::::
:::: {.column width="52%"}
~~~{=latex}
\includegraphics[width=\linewidth]{assets/rician_observations.pdf}
\par{\scriptsize Exact conditional densities with $|\mu|=1$.}
~~~
::::
:::

**Conditional on the noiseless field, the measured magnitude is Rician.**

::: notes
**Main point.** Noise is Gaussian in the complex field. Taking magnitude
changes the distribution of the observation.

**What to say.** A complex noise sample has a real and an imaginary
component. They are independent, zero-mean Gaussian variables with variance
v over two each. Their squared magnitudes add, so the total complex noise
power is v.

Imagine a cloud of noisy complex samples around a fixed noiseless field
mu in the complex plane. The receiver observes each sample's distance from
the origin. Those distances have a Rician distribution. They are
nonnegative and are not generally a symmetric Gaussian fluctuation around
the noiseless magnitude.

The graph shows exact probability densities when the noiseless magnitude
is one and the complex-noise variance takes three values. Larger variance
spreads the distribution and changes its shape. The dashed vertical line
marks the noiseless magnitude, not the mean of every noisy distribution.
Area under a density over an interval gives the probability of observing
a magnitude in that interval.

The Rician label here describes the conditional measurement distribution.
It does not impose a Rician line-of-sight fading model on the propagation
channel. The channel and its path gains were specified separately.
When mu is zero, the Rician distribution reduces to a Rayleigh distribution.

For reference, the conditional density is

$$
p(z\mid\mu,v)=\frac{2z}{v}
\exp\!\left[-\frac{z^2+|\mu|^2}{v}\right]
I_0\!\left(\frac{2z|\mu|}{v}\right),\qquad z\ge0.
$$

**Likely question.** Why not add Gaussian noise after taking magnitude?
That would be a different observation model. Here noise enters the field
before measurement, so the exact fitting rule should respect the resulting
Rician distribution.

**Transition.** The distribution gives a way to score a proposed channel.

**Source.** Current manuscript, Signal Model, complex-noise convention and
Rician likelihood. Plot: exact density under the displayed convention.
:::

## Likelihood scores a candidate channel

A candidate $G$ predicts $\mu_{np}=[GS+B]_{np}$.

Its score is $\mathcal L(G)=\sum_{n,p}\ell(z_{np},\mu_{np},v)$.

For fixed, known $v$, use the stable negative log-likelihood

$$
\boxed{\ell(z,\mu,v)=
\frac{(z-|\mu|)^2}{v}-\log I_{0e}(\kappa)}
\qquad
\kappa=\frac{2z|\mu|}{v},
$$

where $I_{0e}(\kappa)=e^{-\kappa}I_0(\kappa)$ is a scaled Bessel function.

- A lower score means a better fit to the noisy magnitude observations.
- Computing this score requires **no true-channel labels**.

~~~{=latex}
{\scriptsize Terms independent of $G$ are omitted. Better fit alone does not guarantee lower channel error.}
~~~

::: notes
**Main point.** The likelihood evaluates whether a candidate channel
plausibly explains the measured magnitudes and the known noise level.

**What to say.** Given a proposed channel G, we can predict the noiseless
complex field mu at each array element and pilot time. The Rician density
then tells us how plausible each measured magnitude is under that
prediction. Independent observations give a product of densities.
Taking minus the logarithm turns that product into a sum, which is the
negative log-likelihood shown here.

The squared residual is scaled by the noise variance. The Bessel term
accounts for the magnitude observation and its missing phase. I-zero is
the modified Bessel function of the first kind and order zero. It arises
when the unobserved phase of a complex Gaussian sample is integrated out.
It is a standard mathematical function, not a neural-network component.

The scaled function I-zero-e removes the dominant exponential growth of
I-zero. This is a numerical-stability device. With
kappa equal to two z times the magnitude of mu divided by v, the displayed
formula is equivalent to the channel-dependent part of the Rician negative
log-likelihood.

Terms that do not depend on G have been omitted because they do not affect
comparison of candidate channels at the same known v. If v were itself
estimated, the omitted log-v term would have to be restored.

We can evaluate this loss from observations and known quantities without
knowing the true channel. This is why likelihood can support pilot
validation, observation-based training and recovery checks. The later
slides explain how each method uses it.

**Likely question.** Does lower likelihood loss guarantee better NMSE?
No. A candidate can fit noisy measurements better yet have larger channel
error. Likewise, adding a structural filter does not automatically make
every iteration decrease this loss. We assess channel error separately
using simulation truth.

**Transition.** We next define the signal and reference strengths used
throughout the experiments.

**Source.** Current manuscript, How We Score a Channel Estimate.
:::

## SNR and reference strength use different denominators

::: columns
:::: {.column width="48%"}
**Signal-to-noise ratio**

Expected total user power is $K$.

$$
\mathrm{SNR}=10\log_{10}\frac{K}{v},
$$
$$
v=K\,10^{-\mathrm{SNR}/10}.
$$

At $-10$ dB, noise power is ten times total expected user power.
::::
:::: {.column width="48%"}
**Reference-to-signal ratio**

Expected power of one user is $1$.

$$
\mathrm{RSR}=10\log_{10}|b|^2,
$$
$$
b=10^{\mathrm{RSR}/20},
\qquad B_{np}=b.
$$

The simulation uses a constant, known real reference field.
::::
:::

**SNR measures noise difficulty. RSR controls reference strength.**

These are nominal ratios; individual channel realizations have different powers.

::: notes
**Main point.** SNR and RSR control different aspects of the measurement
problem, and the paper normalizes them differently.

**What to say.** Each user's channel has expected power one at each
array element. Pilots also have expected power one. The expected power
of the summed user field is therefore K. SNR compares that aggregate
user power with the complex-noise power v.

For K equal to three, zero dB SNR gives v equal to three. At minus ten dB,
v equals thirty: noise power is ten times the expected power of the
combined user signal. Negative SNR is therefore a meaningful noisy
operating condition, not a negative physical power.

RSR compares reference power with one user's expected power, which is one.
Because the reference is represented by a field amplitude b, converting
RSR in dB to b uses a denominator of twenty. Converting a power ratio to
noise variance uses ten. The reference's amplitude is known and constant
in the stated simulations.

At RSR values of five, twelve and twenty dB, reference powers are
approximately 3.16, 15.85 and 100. These numbers use a single user as the
denominator. For K equal to three, reference power relative to total
user power is RSR minus 10 log10(3) in dB.

Changing SNR changes the noise scale. Changing RSR changes the reference's
strength relative to the user field and affects the phase-dependent
interference. A weak-reference case can therefore remain challenging
even when additive noise is small.

**Terms.** Decibels express a ratio logarithmically. An increase of ten dB
means ten times the power ratio. Zero dB means equal powers.
Nominal means based on expected powers, rather than recalculated from
each particular random channel realization.

**Likely question.** Are channels individually normalized to make every
realized SNR identical? No. Path-gain variance fixes expected power.
Individual channels retain their naturally varying energies.

**Transition.** We can now state exactly which simulated channels and
information each estimator receives.

**Source.** Current manuscript, Signal Model, pilot/reference/noise normalization.
:::

## Simulation assumptions and shared information

::: columns
:::: {.column width="48%"}
**Channel assumptions**

- A static, narrowband linear array with spacing $\lambda/2$.
- Continuous arrival angles and conditioning screens.
- Independent path gains:

$$
\alpha_{\ell k}\sim\mathcal{CN}(0,1/L_k),
\qquad \mathbb E|g_{nk}|^2=1.
$$

Individual channels are not rescaled to equal energy.
::::
:::: {.column width="49%"}
**Focused comparison setup**

| Quantity | Values |
|:---|:---|
| Elements $N$ | $32$ |
| Users $K$ | $3$ |
| Pilots $P$ | $30$ |
| Paths per user | $2$, $4$, or random $3$--$7$ |
| SNR | $-10,-5,0,5,10,15$ dB |
| RSR | $5,12,20$ dB |
::::
:::

Every estimator receives the **same $Z,S,B,v$**.

True channels, path counts and arrival angles are unavailable to the estimators.

::: notes
**Main point.** The comparisons share the observation model and available
information. Their structures and computation can still differ.

**What to say.** The channel model is a narrowband, far-field plane-wave
model over a half-wavelength uniform linear array. It is constant over
the pilot and associated data block. The experiments do not include
hardware measurements, full atomic dynamics, time-varying channels,
wideband delay resolution or near-field wavefront curvature.

Path gains are independent circular complex Gaussians with variance
one over the number of paths for that user. Adding the independent paths
gives expected power one per user and array element. Steering-vector
entries have magnitude one, so the expected squared norm of an N-element
user channel is N. It is not one. Individual channels are not renormalized
to a common energy.

Arrival angles are sampled continuously from minus pi over two to pi over
two. The simulator applies screens for nearly coincident paths and poorly
conditioned steering or pilot matrices. Consequently, this is not a test
of every possible difficult or nearly degenerate channel geometry.
Continuous angles do not mean the test covers all conditioning regimes.

The table describes the focused minus-ten-to-fifteen-dB comparison.
The full study also includes higher SNR values, which will be shown
separately. The path cases are two per user, four per user, and a separate
case where each user's count is independently chosen from three through
seven. Each reference/path group contains 128 independent physical
channel anchors, reused across SNR after changing the noise scale.

Every estimator receives identical magnitudes, pilots, reference and
noise variance. The algorithms do not receive the true channel, path
count or angles. Simulation truth is reserved for scoring errors.
Equal observations and information do not imply equal iteration counts
or equal runtime; we will state method budgets when comparing algorithms.

**Likely question.** Are the sparse method's true angles put on its grid?
No. The benchmark draws continuous angles. Its fixed angular dictionary
is a modeling and regularization choice, not supplied true support.

**Transition.** We finally need to define what constitutes a useful estimate.

**Sources.** Current manuscript, Signal Model and How the Receiver Is Tested.
focused-comparison documentation and frozen GDAP comparison
protocol, including the negative-SNR extension.
:::

## Channel error, decoded bits and processing time

**Channel accuracy: normalized mean squared error**

$$
E_c=10\log_{10}
\frac{\sum_i\|\widehat G_{c,i}-G_{c,i}\|_F^2}
{\sum_i\|G_{c,i}\|_F^2}.
$$

Each setting contains 128 channels. No phase alignment is applied.

| Measure | Meaning |
|:---|:---|
| **BER** | Wrong-bit fraction; same detector |
| **p90 estimation time** | 90th percentile of online runtime |

Plots average **setting-level dB scores**. Pooled error is a different summary.

::: notes
**Main point.** Channel accuracy, communication accuracy and computation
are distinct outcomes. A method can be strong on one and weaker on another.

**What to say.** NMSE compares squared complex-channel error with true
channel energy. The Frobenius norm squared means adding the squared
magnitudes of all matrix entries. Within a setting, we sum squared errors
over 128 channels and divide by the sum of their channel energies.
We then take ten times the base-ten logarithm.

Minus twenty dB means an error-energy ratio of one percent. It does not
mean a one-percent bit error rate, and it is not a one-percent error in
every coefficient's amplitude. The corresponding root energy ratio is
ten percent. More negative NMSE indicates lower normalized channel error.
No arbitrary phase alignment is performed before scoring: the channel is
evaluated in the known reference's phase convention.

The displayed curves average setting-level dB scores equally over the
three path regimes. Learned methods additionally average scores from
three separate fitted models. Their channel predictions are not combined
into an ensemble. Averaging dB scores differs from first pooling all errors
and channel energies. Those summaries can rank methods differently.

BER is the fraction of decoded bits that are wrong. In the benchmark,
all channel estimates enter the same exact Rician magnitude-domain
detector. It tests the possible QPSK symbol vectors using the estimated
channel. Three users give 64 joint QPSK vectors. Each channel transmits
all 64 once, or 384 bits. Data noise is independent of pilot noise,
and all methods receive the same data observations. Zero observed bit
errors do not prove a zero underlying error probability.

The p90 is the ninetieth percentile of measured estimation times.
It includes complete online estimation, including initialization,
rank selection where applicable, filtering, refitting and recovery work.
Offline training, data generation and BER decoding are excluded.
The current campaign uses two timing windows and reports the larger p90.
Those timings cover the original zero-to-sixty-dB grid, not new
negative-SNR timing measurements.

**Likely question.** Can lower channel error fail to improve BER?
Yes. Two channel estimates can produce the same discrete data decisions.
Conversely, an average channel-error score may hide cases important for BER.

**Transition.** The system model and evaluation criteria are now defined.
We can next identify the prior methods and explain the Rician EM update,
before adding spatial filtering and learned control.

**Sources.** Current manuscript, Error Scores and Processing Time.
comparison protocol, scoring implementation and timing summary.
:::

## Prior work and the scope of this contribution

| Established ingredient | Closest reference |
|:---|:---|
| Rician EM-GS for atomic-MIMO detection and channel estimation | Cui, Zeng and Huang |
| Hankel structure in spectrally sparse phase retrieval | Zhang, Chen and Wei, ISIT |
| Learned unrolling for Rydberg channel estimation | Xiao et al., URformer |

**This work develops and studies:**

- HS-GS as a classical structured Rician estimator.
- A compact spatial-filter controller trained on withheld pilots.
- A complete receiver with a fixed trained schedule and recovery checks.

::: notes
**Main point.** State precisely which ingredients are established and
which receiver design this work develops.

**What to say.** Rician EM-GS already exists for atomic-MIMO reception.
Cui, Zeng and Huang cover both detection and pilot-based channel estimation.
Using their EM update for channel estimation is therefore not, by itself,
our novelty claim.

Hankel structure also has precedents. Zhang, Chen and Wei's ISIT method
already alternates amplitude-gradient steps with low-rank Hankel processing
for spectrally sparse phase retrieval. A multipath linear-array channel
has the same underlying sum-of-exponentials structure.

Learned unrolling is also established. URformer learns a replacement for
the Bessel update together with gating and Transformer correction.
Its stated training objective uses true-channel error. Our learned design
retains the exact Rician measurement update and learns a small controller
for spatial filtering from withheld pilot observations.

Within this project, HS-GS provides the classical structured receiver and
an experimental foundation. The merged work's central contribution is the
specific compact controller, its training without channel targets, and
its integration with a fixed trained schedule and observation-based
recovery checks. The evaluation examines channel error, BER and complete
processing time under shared observations.

The adaptive estimator has 188 trainable parameters, including its stage
step sizes. The complete receiver stores this adaptive model and a separate
30-parameter fixed schedule, for 218 neural parameters overall. The later
learned-receiver slides explain this accounting.

**Likely question.** Is HS-GS the first use of Hankel structure in phase
retrieval? No. The claim concerns the particular structured Rician receiver,
its observable control choices and the evidence about where it helps.
The existence of a stronger comparator in some regimes does not erase that
work, but it limits any claim of universal superiority.

**Transition.** First understand the established EM update. Then see
exactly where the spatial structure enters.

**Sources.** [Cui et al., Towards Atomic MIMO Receivers](https://doi.org/10.1109/JSAC.2025.3531528),
especially Sections IV-C and V.
[Zhang et al., Phase Retrieval of Spectrally Sparse Signals](https://doi.org/10.1109/ISIT63088.2025.11195637).
[Xiao et al., URformer](https://arxiv.org/abs/2509.12586).
Current manuscript, Introduction and contribution statement.
:::

## EM-GS alternates two estimation steps

We observe $Z=|Y|$, with latent field $Y=GS+B+W$.

| Step | Operation |
|:---|:---|
| **E-step: average over phase** | $Q^{(t)}=\mathbb E[Y\mid Z,G^{(t)}]$ |
| **M-step: update the channel** | Fit $Q^{(t)}-B\approx GS$ by least squares |

$$
G^{(t)}
\;\longrightarrow\;
Q^{(t)}
\;\longrightarrow\;
G^{(t+1)}.
$$

Repeat from a reference-aware spectral starting estimate.

**Q averages the possible phases under the current estimate.**

::: notes
**Main point.** EM alternates between a probabilistic estimate of missing
complex observations and a channel update based on that estimate.

**What to say.** EM stands for expectation-maximization. The data we see are
the magnitudes Z. Introduce Y as the complex noisy field before magnitude
measurement. Its magnitude is observed, but its phase is missing.

Start with a channel estimate. Together with the known pilots, reference
and noise level, it predicts a distribution for the missing phase at each
observation. The expectation step calculates the conditional mean of Y
under that distribution. We call this complex-valued mean Q.

Q is the expected noisy complex field conditioned on the observed
magnitudes and the current channel. It is not the true noiseless field
and it is not obtained by simply restoring the true phase. Averaging
possible phases generally produces a magnitude smaller than the observed
magnitude. That contraction is the effect of phase uncertainty.

The maximization step subtracts the known reference from Q and finds the
channel that best fits the remaining field through the known pilots.
For the unstructured Gaussian complete-data model, this is a least-squares
problem with a closed-form linear solve.

The two steps repeat. The current estimate shapes the phase distribution;
the resulting conditional field estimate then shapes the next channel
estimate. In our comparisons, the starting estimate is a common
reference-aware spectral initializer. It uses an eigenvector of a
measurement-weighted matrix built from pilots and the reference.

**Terms.** A conditional mean averages possibilities after taking the
observations and current model into account. A latent variable is part
of the model that is not directly observed. Least squares minimizes the
sum of squared residual magnitudes.

**Likely question.** Does iteration guarantee the correct channel?
No. The observed likelihood is nonconvex. Even the exact unfiltered EM
update does not provide a general guarantee of reaching the global optimum.
Initialization can matter. Later structural filtering changes the iteration
again and requires its own analysis.

**Baseline fairness.** Cui, Zeng and Huang explicitly extend biased GS and
EM-GS to known-pilot channel estimation in Section V, Equation (36).
Their primary numerical experiments focus on symbol detection, but this
channel-estimation use is stated in the paper. In our implementation,
known pilots replace the known channel matrix in the linear regression
role, and the unknown is the channel. EM-GS is an appropriate unstructured
baseline, while Sparse EM and HS-GS test the added benefit of spatial
structure. Comparing only against EM-GS would not establish superiority
over strong structured alternatives.

**Transition.** The Rician model makes both steps explicit.

**Sources.** Current manuscript, Exact EM Update.
[Cui et al., Sections IV-C and V](https://arxiv.org/abs/2404.04864).
:::

## The exact Rician EM update

$$
M^{(t)}=G^{(t)}S+B,
\qquad
\kappa=\frac{2Z\odot|M^{(t)}|}{v}.
$$

::: columns
:::: {.column width="56%"}
**Expected complex field**
$$
Q^{(t)}
=Z\odot r(\kappa)\odot
\operatorname{ph}(M^{(t)}).
$$

**Channel update**
$$
G_{\mathrm{EM}}^{(t+1)}
=(Q^{(t)}-B)S^H(SS^H)^{-1}.
$$

$\operatorname{ph}(m)=m/|m|$ for $m\ne0$.

$\odot$: entrywise product. $S^H$: conjugate transpose.
::::
:::: {.column width="42%"}
~~~{=latex}
\centering\includegraphics[width=\linewidth,height=0.42\textheight,keepaspectratio]{assets/bessel_ratio.pdf}
\par{\small $r(\kappa)=I_1(\kappa)/I_0(\kappa)$.}
~~~
::::
:::

Small $\kappa$: stronger contraction. Large $\kappa$: $r(\kappa)$ approaches $1$.

::: notes
**Main point.** The Bessel ratio determines how much phase uncertainty
contracts the conditional field mean.

**What to say.** M is the noiseless complex field predicted by the current
channel. Kappa combines the observed magnitude, the predicted magnitude
and the known complex-noise variance. It is computed separately for each
element and pilot observation.

The E-step keeps the phase direction of M but multiplies the observed
magnitude Z by the ratio I-one over I-zero. These are modified Bessel
functions of the first kind, of orders one and zero. For nonnegative
kappa, the ratio starts at zero and increases toward one.

For small kappa, the posterior phase is uncertain and its complex mean
contracts toward the origin. For large kappa, that posterior is concentrated
and Q approaches the observed magnitude with the phase of M. The plotted
curve is the exact mathematical ratio, not a fitted neural function or
an experimental performance curve. Kappa is a local concentration
quantity, not simply the global SNR.

If M is zero, the conditional phase is uniform and Q is zero. The
implementation handles this case explicitly rather than dividing by zero.
The Bessel ratio is evaluated using exponentially scaled functions to
avoid numerical overflow; the exponential factors cancel in the ratio.

The M-step subtracts B before fitting the pilots. S-H means conjugate
transpose. The pilot Gram matrix S S-H must be invertible. In code we
use a linear solve rather than explicitly forming its inverse. Gaussian
pilots are not assumed to give an identity Gram matrix.

The exact step can also be written as
$$
G_{\mathrm{EM}}^{(t+1)}
=G^{(t)}+(Q^{(t)}-M^{(t)})S^H(SS^H)^{-1}.
$$
This form will help explain the connection to an amplitude-gradient step.

**Likely question.** Why is the E-step magnitude smaller than the measured
magnitude? Each possible complex field has the observed magnitude, but
averaging fields with different phases partially cancels them. The
conditional mean need not lie on the observed-magnitude circle.

**Transition.** This update uses the observation model. It does not yet
exploit the few-path structure across array elements.

**Sources.** Current manuscript, Exact EM Update, and the verified posterior
field implementation. Original atomic-MIMO EM-GS:
[Cui et al.](https://doi.org/10.1109/JSAC.2025.3531528).
:::

## A few paths give a low-rank Hankel matrix

For one user's sequence $g=(g_0,g_1,g_2,g_3,g_4)^T$:

::: columns
:::: {.column width="48%"}
$$
\mathcal H(g)=
\begin{bmatrix}
g_0&g_1&{\color{blue}g_2}\\
g_1&{\color{blue}g_2}&g_3\\
{\color{blue}g_2}&g_3&g_4
\end{bmatrix}.
$$

Entries are constant along each **antidiagonal**.
::::
:::: {.column width="48%"}
A single path has $g_n=\alpha a^n$, with $a=e^{-j\pi\sin\theta}$.
$$
\mathcal H(g)=
\alpha
\begin{bmatrix}1\\a\\a^2\end{bmatrix}
\begin{bmatrix}1&a&a^2\end{bmatrix}.
$$

One outer product has rank at most one.
::::
:::

For $L$ paths and an $m\times q$ lift:
$$
\operatorname{rank}\mathcal H(g)\le\min(L,m,q).
$$

At $N=32$, the lift is $17\times16$. Noise generally fills the smaller singular modes.

::: notes
**Main point.** The low-rank property follows from the multipath model,
not from an arbitrary reshaping trick.

**What to say.** Take one user's channel values along the array and arrange
overlapping samples into a Hankel matrix. Every entry at row i and column j
contains sample g at index i plus j. Entries along an antidiagonal therefore
repeat the same value. The three blue entries in the small example are all g2.

For a single path, define a equal to exp of minus j pi sine theta.
Then g_n equals alpha times a to the n. The displayed matrix factors into
one column vector times one row vector, multiplied by alpha. This is an
outer product, so its rank is at most one. The row is the ordinary
transpose of the column, not its conjugate transpose.

With several paths, the Hankel matrix is the sum of one such outer product
per path. Its rank is therefore no greater than the number of paths or
either matrix dimension. Coincident spatial frequencies or zero gains can
reduce it further. Distinct paths with sufficient dimensions give the
familiar low-rank exponential structure.

The paper uses q equal to ceiling of N over two and m equal to N minus q
plus one. For 32 array elements this gives 17 rows and 16 columns.
It is applied separately to each user's spatial channel sequence.

**Terms.** Rank is the number of independent matrix directions.
Singular value decomposition, abbreviated SVD, expresses a matrix as
U times Sigma times V-H. The singular values in Sigma are nonnegative
strengths of those modes. Exact noiseless low rank gives zero singular
values beyond the signal subspace. In practice, estimation noise and
model mismatch generally make the matrix full rank.

The small modes are not guaranteed to contain only noise: weak paths can
also occupy them. Also, lifting repeats samples, so the resulting matrix
noise is correlated. Generic matrix-denoising guarantees do not
automatically apply to the noise produced by a nonlinear receiver update.

**Likely question.** Is low rank a new property proposed in this work?
No. It is established structure for sums of exponentials. Our work uses
it within the specified receiver and studies how to control the filtering.

**Transition.** HS-GS alternates the Rician measurement update with a filter
built from this Hankel structure.

**Sources.** Current manuscript, Hard and Smooth Hankel Filters.
[Zhang et al., ISIT](https://doi.org/10.1109/ISIT63088.2025.11195637)
uses the same spectral-sparsity foundation in phase retrieval.
:::

## HS-GS: Rician EM with hard Hankel filtering

For each user, apply the filter after the EM update:
$$
g^{(t+1)}_k=
\mathcal H^\dagger\!
\left[\mathcal T_r\!\left(\mathcal H(g_{\mathrm{EM},k}^{(t+1)})\right)\right].
$$

::: columns
:::: {.column width="48%"}
**One filtering sweep**

1. Lift the channel into a Hankel matrix.
2. Keep its $r$ largest singular values.
3. Average antidiagonals to recover a channel vector.

$\mathcal T_r$: rank-$r$ SVD truncation.
::::
:::: {.column width="48%"}
**Choose $r$ from pilots**

1. Fit on 21 pilots; validate on 9.
2. Test $r=1,\ldots,16$, using 25 updates per candidate.
3. Select by Rician loss, then restart on all 30 pilots for 100 updates.
::::
:::

~~~{=latex}
{\small Current comparison: one sweep per update, Rician validation.\par
Earlier default: four sweeps per update, amplitude-error validation.}
~~~

::: notes
**Main point.** HS-GS combines the statistical measurement update with
hard spatial filtering, and chooses filtering complexity from observed pilots.

**What to say.** First perform the exact Rician EM channel update.
For each user's updated channel column, form its Hankel matrix and compute
its singular value decomposition. Retain the largest r singular values
and set the rest to zero. That is the rank-r truncation operator T-r.

The truncated matrix need not remain exactly Hankel. We therefore average
entries along each antidiagonal to recover one sequence value for each
array position. H-dagger denotes this inverse of the lifting operation
through antidiagonal averaging; it is not the pseudoinverse of the
numerical Hankel data matrix.

One sweep means one truncation followed by this averaging. Repeating
these operations gives the Cadzow-style sweeps used in the earlier
implementation. A finite number of sweeps is not an exact projection
onto the intersection of all rank-r and Hankel matrices. In particular,
restoring Hankel consistency can increase matrix rank again.

The true path count is unavailable. We instead choose a shared rank for
the users by splitting the 30 pilots into 21 fitting and nine validation
columns. Each candidate rank receives 25 fitting updates. Its estimate
predicts the withheld observations, and the rank with the lowest
validation Rician loss is selected. We then restart from the common
initializer and refit using all 30 pilots for 100 updates.

For the 17-by-16 lift, rank sixteen permits a structural bypass. A
validation-selected rank is a complexity choice and need not equal the
physical path count, especially in noise or when different users have
different path counts.

The latest matched comparison uses one sweep and Rician-loss selection.
The historical default used four sweeps and squared amplitude-error
selection. Those versions must be labeled separately when we show results.

**Likely question.** Does the filter preserve EM's likelihood improvement?
Not automatically. Hard truncation is not the exact unconstrained EM
M-step and does not generally minimize the complete-data surrogate under
the combined constraints. A filter can also remove weak but useful paths.

**Transition.** Hankel filtering is also used by the ISIT algorithm.
The measurement update is the important distinction to inspect next.

**Sources.** Current manuscript, Hard and Smooth Hankel Filters.
matched-comparison protocol and HS-GS control implementation.
:::

## Relationship to ISIT GDAP and Fast GDAP

| HS-GS | Adapted GDAP / Fast GDAP |
|:---|:---|
| Rician EM and channel solve | Amplitude-gradient step |
| Hankel truncation and averaging | Hankel filtering; tangent projection in Fast GDAP |

Adapted amplitude objective:
$$
f_{\mathrm A}(G)=\frac{1}{2NP}
\big\|\,|GS+B|-Z\,\big\|_F^2.
$$

- Reference inside the magnitude; Hankel filtering per user.
- Shared observations, initializer and rank-selection protocol.
- 100 final updates and one sweep; runtime measured separately.

~~~{=latex}
{\scriptsize Large-$\kappa$ EM approaches Gram-preconditioned amplitude fitting.
General GDAP equivalence does not follow.}
~~~

::: notes
**Main point.** The comparison shares the physical model and information,
while preserving the defining measurement updates of the algorithms.

**What to say.** Zhang, Chen and Wei study spectral sparsity through a
Hankel representation. GDAP uses an amplitude-gradient step followed
by hard low-rank Hankel processing. Fast GDAP uses the previous low-rank
factors to add a tangent-space projection intended to reduce projection
cost. It remains a different iteration from GDAP.

Their stated phase-retrieval model is homogeneous, with measurements
of the form magnitude of A times x, and the algorithm takes a rank.
Our comparison adapts the forward map to G times S plus B, including
the reference inside the magnitude. Each user's spatial channel column
gets its own Hankel lift. We retain the amplitude objective and the
authors' unprojected backtracking logic.

We give all hard-rank methods the same pilot split, candidate ranks,
candidate fitting budget and validation criterion. Each method chooses
its own rank. They then restart and refit on all pilots with 100 final
updates. The comparison uses one Hankel sweep per update. These controls
match specified work units and information, not identical arithmetic
cost or measured runtime.

In the adapted GDAP core, noise variance is not part of the amplitude
gradient. It is used by the shared Rician rank-validation procedure.
It would therefore be misleading to say the whole GDAP comparison
receives no noise information.

For large kappa, the Bessel ratio approaches one. The EM step approaches
$$
G^+=G-
\big(M-Z\odot\operatorname{ph}(M)\big)S^H(SS^H)^{-1}.
$$
The amplitude gradient for the normalized objective is
$$
\nabla f_{\mathrm A}(G)=
\frac{\big(M-Z\odot\operatorname{ph}(M)\big)S^H}{NP}.
$$
The extra right multiplication by the inverse Gram matrix is important.
Exact identification with a scalar-step GDAP update requires additional
conditions, such as a scalar-identity pilot Gram matrix and matching
step size, filtering and initialization. Random pilots do not generally
satisfy that identity.

**Likely question.** Why can GDAP and Fast GDAP have close curves?
Fast GDAP targets the low-rank processing cost. It does not promise better
accuracy. Similar curves do not mean the implementations are identical,
and small matrix sizes can limit a practical speed advantage.

**Sources.** [Zhang et al., ISIT](https://doi.org/10.1109/ISIT63088.2025.11195637),
Algorithms 1 and 2, and the [authors' implementation](https://github.com/Aragornll-Zhang/spec_sparse_pr).
Our affine adaptation and frozen comparison protocol.
:::

## Sparse + EM: a dictionary-based counterpart

Represent the channel as
$$
G=A_DX,\qquad
A_D\in\mathbb C^{N\times D},\quad X\in\mathbb C^{D\times K}.
$$

After the same Rician E-step, approximately solve
$$
\min_X\;
\frac12\|A_DXS-(Q-B)\|_F^2
+\lambda\|X\|_1,
\qquad
\lambda=c\sqrt{vP\log D}.
$$

- Columns of $A_D$ are fixed candidate spatial patterns.
- The $\ell_1$ penalty favors a small set of active coefficients.
- Soft-thresholding shrinks magnitudes and keeps the input phase when nonzero.

**Shared information:** the same $Z,S,B,v$ and starting channel estimate.

~~~{=latex}
{\scriptsize Our adapted comparator uses $D=128$ or $256$. It receives no true angles or path count.}
~~~

::: notes
**Main point.** Sparse + EM shares the Rician observation update with
HS-GS but expresses the structural preference through dictionary coefficients.

**What to say.** Build a matrix A-D whose columns are candidate spatial
patterns on a uniform spatial-frequency grid. This is an angle-domain
representation, but uniform spatial frequency is not the same as
uniform physical angle. The dictionary columns have unit Euclidean norm.

X gives the complex weight of each candidate pattern for each user.
Multiplying A-D by X produces a channel estimate G. Following the
same exact Rician E-step, the approximate M-step fits the expected field
while penalizing the sum of coefficient magnitudes. Here the complex
ell-one norm means sum of the absolute values of the complex entries.

The solver uses a finite number of ISTA/FISTA proximal iterations.
A gradient step reduces the quadratic fitting term. Complex soft
thresholding then shrinks a coefficient's magnitude by a threshold,
sets it to zero if it is too small, and preserves its phase when nonzero.
FISTA adds acceleration with restarts when required. This is a finite
generalized-EM computation, not an exact globally solved nonlinear problem.

Lambda scales with noise variance, pilot count and dictionary size.
Its multiplier and the finite iteration budgets are calibrated and
frozen before the comparison. These are different controls from hard
rank selection. The latest configurations use 128 or 256 columns and
different outer and inner budgets from the HS-GS rank-search pipeline.
Equal observations therefore do not imply equal computation.

Across the full SNR range, the frozen Sparse/EM policy sometimes selects
direct EM100 instead. In the focused minus-ten-to-fifteen-dB comparison,
it uses the penalized sparse solver. Interpret the whole-range curve
as that frozen policy, not as one sparse configuration used everywhere.

This penalty can suppress many noise-driven coefficients and can be
effective at low SNR. That is a plausible regularization mechanism,
not proof that every low-SNR gain is caused by one factor. The measured
comparison and the diagnostic discussed in the backup notes establish
the observed behavior.

The grid is not an unavoidable quantization barrier in this implementation.
For the oversampled Fourier frame,
$$
A_DA_D^H=(D/N)I.
$$
It spans the whole N-dimensional channel space. An off-grid channel
can therefore be represented using more coefficients. The grid and
sparsity penalty affect which representations are favored.

**Likely question.** Does Sparse + EM get extra true-channel information?
No. It receives the same observations, pilots, reference, variance and
starting channel. It does not receive true paths, support, angles or
realized channel norm. It is our implemented structural comparator;
we do not claim the general sparse-EM idea as a new contribution.

**Transition.** We have now introduced the classical methods.
The next section will explain the limitations of hard filtering and
the learned smooth-filter controller.

**Sources.** Project sparse-EM reference and optimized implementations,
their frozen comparison settings, and the protocol.
For the established accelerated proximal method:
[Beck and Teboulle, FISTA](https://doi.org/10.1137/080716542).
:::

## Limits of hard rank filtering

Hard filtering **keeps $r$ singular modes and discards the rest**.

- Small modes can contain weak paths as well as noise.
- A rank chosen from noisy pilots can remove useful structure.
- Searching several ranks requires repeated estimation.

**Design question:** Can the receiver adjust filtering strength continuously?

::: notes
**Main point.** Hard filtering can reduce noise, but its keep-or-discard
decision can also remove channel information.

**What to say.** A low-rank Hankel model is motivated by the propagation
paths. In the noiseless model, a few distinct spatial frequencies produce
a low-rank matrix. After a noisy nonlinear estimation update, however,
there is no perfect boundary between useful and unwanted singular modes.
A small singular value can reflect a weak path, noise, or both.

Hard truncation keeps the largest r singular values and sets the others
to zero. Choosing a smaller r imposes more structure but can discard
useful components. Choosing a larger r preserves more components but
can retain more estimation noise. This is a bias-versus-variance tradeoff,
not a rule that either stronger or weaker filtering always wins.

Our classical method chooses r using withheld pilots. That makes the
choice observable, but validation still has finite noisy data. The
selected rank need not equal the physical number of paths, and our shared
user rank need not suit every user equally. Trying all candidate ranks
also adds work before the final all-pilot refit.

Repeated truncation and antidiagonal averaging are finite filtering
sweeps. More sweeps do not, by themselves, guarantee lower channel error.
The filter can also undo the fitting improvement of the preceding EM
step. These are reasons to investigate other controls; they do not prove
that a learned method will outperform hard filtering.

**Terms.** A singular mode is one component of the SVD representation.
Bias is systematic distortion introduced by the estimator; variance is
its sensitivity to random observations. Neither quantity is measured
separately by the illustrative reasoning on this slide.

**Likely question.** Why not simply choose the true path count?
It is unavailable to the receiver. Even as an oracle diagnostic, physical
path count need not be the best finite-noise filtering rank: close spatial
frequencies and weak gains can make their contributions difficult to resolve.

**Transition.** The next filter reduces singular values smoothly and
separately controls how much of that correction enters the channel estimate.

**Sources.** Current manuscript, Hard and Smooth Hankel Filters and What
the Update Bounds Mean; classical HS-GS implementation and rank-selection
protocol discussed on the preceding slides.
:::

## Smooth filtering with three controls

$$
G_{\rm dc}=G+\gamma(G_{\rm EM}-G).
$$

$$
\widehat\sigma_i=\frac{\sigma_i^3}{\sigma_i^2+\tau^2},
\qquad
g^+=(1-\beta)g_{\rm dc}+\beta\widetilde g.
$$

Here $\widetilde g$ is the channel after smooth Hankel filtering.

- **$\gamma$:** movement toward the EM update.
- **$\tau$:** singular-value shrinkage strength.
- **$\beta$:** fraction of the spatial correction applied.

::: notes
**Main point.** The learned stage separates the measurement update,
the strength of spatial filtering, and the amount of filtering applied.

**What to say.** First compute the same exact Rician conditional field
mean Q and the corresponding unrelaxed EM channel estimate G-EM.
The stage then moves from its current estimate G toward G-EM, with
gamma controlling the distance. Gamma equal to one gives that full EM
update; a value below one takes a shorter step; a value above one
extrapolates beyond it.

For each user, lift the relaxed estimate g-dc into its Hankel matrix H.
The smooth filter replaces each singular value sigma with sigma cubed
divided by sigma squared plus tau squared. Larger tau produces stronger
shrinkage. For positive tau, a nonzero singular value is reduced but is
not set exactly to zero. This is a smooth structural preference, not an
exact rank constraint.

Average the filtered matrix's antidiagonals to obtain the channel
written as g-tilde. More explicitly,
$$
\widetilde g=\mathcal H^\dagger F_\tau(\mathcal H(g_{\rm dc})).
$$
Beta mixes that channel with the relaxed EM result. Beta near zero
applies little spatial correction; beta near one applies nearly all of it.
Beta does not mix two separately trained channel predictors.

The actual parameterizations are
$$
\gamma_t=2\operatorname{sigmoid}(a_t),\qquad
\tau_{t,k}=s_{H,k}[0.001+\operatorname{softplus}(u_{t,k})],
\qquad \beta_{t,k}=\operatorname{sigmoid}(w_{t,k}),
$$
where s-H equals the Hankel Frobenius norm divided by square root q.
It is the RMS singular-value scale. The 0.001 floor is on the relative
threshold. The implementation also protects the scale at zero.
The controller outputs u and w; the ten gamma logits a-t are separate
learned parameters. Initially gamma is one, beta is 0.1, and the relative
threshold is 0.1.

The filter can be evaluated using a linear solve:
$$
F_\tau(H)=H-\tau^2H(H^HH+\tau^2I)^{-1}.
$$
This avoids differentiating through singular vectors for the filter.
The controller still computes singular values for its inputs, so the
whole estimator is not SVD-free.

**Qualification.** For fixed tau, this filter cannot increase the matrix
Frobenius norm, and its correction is bounded by square root q times
tau over two. Neither statement guarantees lower channel error.
Relaxation with gamma between zero and two decreases the EM quadratic
surrogate before filtering, but the later filter can undo that decrease.
The complete learned iteration has no general convergence or BER guarantee.

**Likely question.** Are tau or beta estimated path counts?
No. They control continuous filtering and mixing; neither is a physical
path-count estimate.

**Transition.** A small shared network chooses tau and beta from observable
features of the current estimation problem.

**Sources.** Current manuscript, Ten Estimation Stages and What the Update
Bounds Mean; sahure/model.py, AdaptiveHankelEstimator.forward; sahure/math.py,
smooth_shrink.
:::

## A compact controller for spatial filtering

$$
8\ \text{features}
\;\longrightarrow\;
16\ \text{SiLU units}
\;\longrightarrow\;
2\ \text{outputs controlling }\tau,\beta.
$$

- **Spectrum:** effective rank, largest share, smaller-mode share.
- **Measurements:** residual and noise/pilot-conditioning proxy.
- **Context:** pilot support, array size and stage number.

One network is shared across **users and all ten stages**.

**188 adaptive parameters:** 178 network parameters + 10 stage step sizes.

**218 stored overall:** adaptive estimator + a 30-parameter fixed schedule.

::: notes
**Main point.** The network controls a specified spatial filter using a
small feature vector; it does not directly output the entire channel.

**What to say.** At each of ten stages and for each user, calculate eight
features from the relaxed EM estimate and the available observations.
Pass them through the same network: a linear layer from eight values to
sixteen, a SiLU activation, and a linear layer from sixteen values to two.
SiLU is the function x times sigmoid of x. Its output helps the controller
learn nonlinear relationships between the features and filtering choices.

The network's two outputs are transformed into a positive relative
threshold and a mixing value between zero and one. Multiplying the
relative threshold by the current Hankel scale gives tau. These outputs
can vary by received block, user and stage, even though the network
weights are shared and remain frozen during inference.

For precise definitions, let the singular values of the current user's
Hankel matrix be sigma-i in descending order, and let p-i equal sigma-i
divided by their sum. The first three features are:

1. exp of minus sum p-i log p-i, divided by q: normalized effective rank;
2. p-one: the largest singular value's share;
3. the summed p-i values for the smallest ceiling-of-q-over-two modes.

These shares use singular values, not squared singular values or energy.

The fourth feature is log of one plus the mean squared amplitude residual
divided by v. It averages over the whole observed block and is repeated
for each user. The fifth is
$$
\log\left(1+
\frac{v\operatorname{tr}[(SS^H)^{-1}]}{K\widehat p_k}\right),
\qquad \widehat p_k=\frac{\|g_{{\rm dc},k}\|_2^2}{N}.
$$
This is an observable proxy for noise and pilot conditioning relative to
estimated user power. It is not the exact covariance of the nonlinear
channel-estimation error. The remaining features are P over 2K, log q,
and stage progress (t+1)/10. Small numerical floors protect divisions
and logarithms. No feature uses the true channel, angles or path count.

The first layer has 8 times 16 weights and 16 biases: 144 parameters.
The second has 16 times 2 weights and two biases: 34 parameters.
Together they give 178. Ten separately learned stage logits set gamma,
giving 188 parameters in the adaptive estimator. Gamma varies by stage
but not by user or received block; it is not a controller output.

The complete receiver also stores a fixed schedule with three learned
values per stage: gamma, relative threshold and beta. Ten stages give
30 additional parameters, so the total is 218. Its absolute tau still
scales with the current Hankel norm. The receiver selects one of these
two learned starts for a block; it does not run an ensemble of both.
Stored decision tables are additional receiver settings, not neural weights.

**Likely question.** Does a small parameter count guarantee fast inference?
No. The computation also includes EM updates, singular-value features,
matrix solves and any later refinement or recovery. We measure the full
receiver runtime separately.

**Transition.** The next question is how to train these parameters when
the channel itself is not supplied as the target.

**Sources.** Current manuscript, Ten Estimation Stages and Training Without
Knowing the True Channel; sahure/model.py, architecture and feature
construction; training implementation and its parameter-count assertion.
:::

## Training without true-channel targets

**Training example:** 39 pilot columns = **30 inputs + 9 withheld**.

Estimate $\widehat G_A$ from the input pilots, then score the withheld pilots:
$$
\mathcal L_{\rm hold}
=\operatorname{mean}_{n,p\in V}
\ell\!\left(Z_{np},[\widehat G_A S_V+B_V]_{np},v\right).
$$

- Backpropagate this Rician prediction loss through ten stages.
- Change the training split; select the checkpoint on separate validation data.
- **Deployment:** use all 30 available pilots with frozen weights.

No true channel enters the training loss.

::: notes
**Main point.** Withheld noisy measurements provide the training signal,
while the estimator receives only its input subset.

**What to say.** Each example in the deployed model's training study
contains 39 simulated pilot observations of one fixed channel. A random
split gives 30 input columns A and nine withheld columns V. The
estimator receives the input measurements, their pilots and reference,
and the known noise variance. Its spectral initializer and all stage
features use only those input columns.

The estimator produces G-hat-A. Combine that channel with the withheld
pilot symbols and reference to predict the complex mean field on V.
The Rician likelihood measures how well that field explains the nine
withheld magnitudes. Average the negative log-likelihood over their
array elements and pilot columns to obtain the displayed training loss.

The computer differentiates that loss through the ten estimation stages.
Adam updates both the shared controller weights and the ten step-size
logits. A lower withheld loss rewards better prediction of observations
that were absent from the estimator's input. It does not directly reward
matching a supplied true-channel matrix.

The split changes during training. The measurement noises in disjoint
pilot columns are independent conditional on the shared channel and
known design. The pilot matrix is screened jointly before splitting,
so we should not describe the two pilot-design subsets as unconditionally
independent. The model remains tied to its simulation distribution and
the assumed Rician noise law; removing channel targets does not remove
those assumptions.

The study uses 16,384 training examples and 2,048 separate validation
examples, 20 epochs, batch size 32 and Adam learning rate 0.001.
Checkpoint selection averages the withheld Rician loss equally across
126 SNR/reference/path-regime groups and includes the untrained
checkpoint. The three training runs use the same underlying data
population with different training seeds. Training uses single precision;
the final evaluation uses double precision.

At deployment, the receiver has 30 pilots and uses all of them as inputs.
There are no nine extra validation pilots and no online weight training.
The 39 observations are a training requirement of this study, not the
deployment pilot budget. This 30-input-plus-nine-target construction is
also distinct from the classical rank search's 21/9 split within 30 pilots.

**Qualification.** Optimizing this predictive likelihood does not prove
unbiased channel-MSE learning, global identifiability or BER improvement.
Those outcomes require separate evaluation. The label-free claim is
specifically about fitting the learned estimator without true-channel
targets. It does not mean that every later receiver-design decision was
selected without simulated performance information.

**Likely question.** If the training data are simulated, why not simply
use the true channel? The simulator permits a supervised comparison,
but this estimator's loss deliberately uses measurements only. This
tests a training route that would not require channel labels when suitable
additional pilot observations and model calibration are available.

**Transition.** A trained estimator is one component. The complete receiver
also selects its starting schedule and checks whether recovery is needed.

**Sources.** Current manuscript, Training Without Knowing the True Channel;
the deployed pilot-training protocol (context30 configuration) and training
implementation; the implemented Rician negative log-likelihood.
:::

## Complete receiver and recovery checks

**Start with one ten-stage model**, using nominal SNR $s$:

| Region | Chosen model |
|:---|:---|
| $s\le30$ dB | Adaptive controller |
| $s>30$ dB | Learned fixed schedule |

- **Above 20 dB:** a stored policy selects extra EM steps and final filtering.
- **Weak reference, above 30 dB:** a large fitted residual can trigger a new algebraic start, followed by 20 EM steps.
- Keep the alternative only if it improves the **fitting Rician likelihood**.

**In the $-10$ to $15$ dB plots, the complete receiver equals the adaptive core.**

::: notes
**Main point.** The complete receiver includes a learned core, stored
refinement decisions and a conditional recovery procedure. Their contributions
must be separated when interpreting results.

**What to say.** Use the adaptive controller through 30 dB and the learned
fixed schedule above 30 dB. Run only the chosen ten-stage model.
The fixed schedule stores gamma, relative tau and beta per stage;
its absolute threshold still scales with the current Hankel matrix.

The routing SNR $s=10\log_{10}(K/v)$ uses supplied noise variance and
expected signal power. It does not use realized channel power.
Reference strength comes from the known reference field.

At SNR at most 20 dB, return the adaptive output directly. Above 20 dB,
the stored SNR/reference policy chooses zero, ten, twenty or forty
additional exact EM steps and an optional final filter. On the tested
grid, the extra steps and final filter remain zero through 30 dB.
The stored policy uses the nearest tested setting, choosing the lower
setting on ties. These offline choices are frozen before the final test.

**Recovery trigger.** Construct the complete incumbent estimate $G_0$
first. Recovery is eligible only when the nearest reference bin is 5 dB
and $s>30$ dB. For each antenna, evaluate the noise-scaled fitted residual

$$
R_n=\frac{2}{Pv}\sum_p
\left(Z_{np}-|[G_0S+B]_{np}|\right)^2.
$$

Trigger recovery if $\max_n R_n>2$. Taking the maximum can expose one
poorly fitted antenna that a global average would hide. This is an
operational residual threshold, not a calibrated failure probability.

**Alternative start.** The implemented algebraic initializer requires
three users, a nonzero reference repeated over pilots, and an intensity
design with rank 15 and condition number at most $10^8$. Squaring the
magnitudes and subtracting the known noise mean gives a linear
least-squares problem with six real channel coordinates and nine
quadratic nuisance coordinates. The channel coordinates provide a
different starting estimate. The Gaussian fitting pilots matter:
constant-modulus pilots can make this particular intensity design
rank-deficient.

Run twenty exact EM updates from that alternative start, followed by the
inherited final-filter rule. In the eligible weak-reference bin, that
final filter is bypassed. These are not twenty more updates from the
incumbent. No new online pilots or weight training are needed.

**Acceptance.** Replace the entire channel only if the valid, finite
alternative improves mean fitting Rician negative log-likelihood by
more than $10^{-12}$. Otherwise retain the incumbent. This protects
computed fitting score, not true-channel NMSE, BER or fit to new data.
Count every recovery attempt in runtime.

**How this affects the contribution claim.** Recovery is a separate
wrapper targeting selected high-SNR, weak-reference failures. It cannot
explain improvements in the minus-ten-to-fifteen-dB comparison, where the
complete receiver is exactly the adaptive core. Present its benefit only
with the relevant recovery ablation.

**Likely question.** Does the receiver know when its channel estimate is
wrong? It knows its residual and likelihood on the observed pilots.
The true channel is unavailable, so those checks provide limited
observable evidence rather than a true-error certificate.

**Transition.** Next, compare the learned core, recovery and runtime separately.

**Sources.** Current merged manuscript, complete-receiver and recovery
sections; frozen inference policy and the algebraic-start implementation.
:::

## Matched observations and declared computation

Every method receives the same **$Z,S,B,v$** and physical channel cases.

| Method family | Online work in this comparison |
|:---|:---|
| EM-GS | 100 EM updates |
| HS-GS, GDAP, Fast GDAP | 25 updates per candidate rank; 100 final updates |
| Learned receiver | Ten learned stages in this SNR range |
| Sparse + EM | Frozen outer/inner budgets and penalty policy |

Rank-based methods use **one Hankel sweep** and Rician rank selection.

$N=32$, $K=3$, $P=30$; **128 channels per setting**.

::: notes
**Main point.** All methods see the same estimation problem and available
information. Their complete computational costs are reported separately.

**What to say.** The array has 32 elements and three users. Every estimator
receives the same 30-pilot magnitude block, realized pilot matrix, known
reference and noise variance. The physical channel and noisy observations
are paired across methods. The underlying spectral starting channel is
shared, although the subsequent algorithms use different updates.

The focused experiment has six SNR values, minus ten, minus five, zero,
five, ten and fifteen dB. Each is combined with three reference strengths,
five, twelve and twenty dB, and three path regimes: two paths per user,
four paths per user, or an independently drawn three-to-seven count per
user. This gives 54 conditions, with 128 channels each.

There are 1,152 independent physical channels across the nine
reference/path groups. These channels are reused across SNR with a
changed noise scale, giving 6,912 coupled SNR cases. Neither the reused
SNR cases nor the three trained models create additional independent
physical channels. The negative-SNR extension was frozen separately.

The three rank-based methods each select their own rank from one through
sixteen. They fit on 21 pilots and validate on nine using Rician likelihood,
with 25 updates per rank. They then restart and refit on all 30 pilots
for 100 updates. Each uses one Hankel sweep per update. EM-GS uses
100 final updates without rank selection.

This HS-GS control differs from the historical manuscript default, which
used four sweeps and amplitude-based rank validation. State the displayed
variant explicitly. GDAP and Fast GDAP are affine multiuser adaptations
of the ISIT algorithms, with the known reference inside the magnitude.
They are not reproductions of the ISIT paper's original noiseless setup.

The learned method uses its ten-stage core throughout this focused range.
Sparse + EM retains its frozen, condition-selected outer and inner
iteration counts and noise-scaled penalty. These two methods do not
share the classical 100-update rank-search budget. Counting an EM stage,
a proximal iteration and a Hankel sweep as identical operations would
misrepresent their costs. The later runtime slide addresses this.

**Likely question.** Does the sparse estimator get true angles or path
counts? No. It has a fixed dictionary and a sparsity preference, but no
oracle support, angles, channel norm or path count.

**Transition.** With the information and budgets stated, we can interpret
the performance curves without treating the comparison as an isolated
test of just one mathematical ingredient.

**Sources.** Frozen main and negative-SNR comparison protocols;
the learned-receiver presentation manifest and underlying condition summaries.
:::

## Channel error from $-10$ to $15$ dB

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.64\textheight,keepaspectratio]{assets/final_results_main_nmse.pdf}
\end{center}
~~~

**Sparse + EM leads at low SNR; Hankel methods become stronger as SNR rises.**

~~~{=latex}
{\scriptsize Path-regime means; lower is better. Learned curve: mean scores of three fits, not an ensemble.}
~~~

::: notes
**Main point.** Spatial regularization improves estimation, but the best
choice depends on the operating regime. The learned receiver does not
win every comparison.

**How to read the plot.** The horizontal axis is nominal input SNR and
the vertical axis is channel NMSE in dB; lower curves indicate less
normalized channel error. Each panel fixes reference strength. The shaded
part marks negative SNR. Markers are measured SNR points; straight lines
only connect them.

Within each path/reference/SNR condition, NMSE is ten times the base-ten
logarithm of total squared channel error divided by total channel energy
over 128 channels. Each plotted value then averages the three path-regime
dB scores equally. This is not a pooled energy ratio across regimes.
The learned curve additionally averages scores from three frozen fits;
their channel predictions are not combined.

**What the results show.** Sparse + EM has the lowest reference-averaged
NMSE at minus ten, minus five, zero and five dB in this focused view.
At minus ten dB, its reference-averaged score is minus 1.64 dB, compared
with minus 0.94 dB for the learned receiver, plus 1.48 dB for HS-GS
and plus 5.36 dB for EM-GS. Thus the learned method improves over the
matched HS-GS control by about 2.42 dB here, while Sparse + EM remains
about 0.70 dB better than the learned method.

At zero dB, the reference-averaged scores are minus 10.86 dB for
Sparse + EM, minus 10.05 dB for the learned receiver and minus 9.19 dB
for HS-GS. At fifteen dB, the ordering changes: HS-GS gives minus
26.04 dB, the learned receiver minus 25.62 dB and Sparse + EM minus
23.02 dB. The learned method is about 2.60 dB better than Sparse + EM
there, while HS-GS remains about 0.42 dB better than the learned method.
These reference averages summarize the panels; they are not additional
independent experiments or confidence statements.

The Rician HS-GS advantage over the adapted amplitude-based methods is
most apparent with a weak reference in noisier conditions. With a
stronger reference and higher SNR, their curves can be close. GDAP and
Fast GDAP have different operations even where their plotted scores
overlap. This is a comparison of complete configured algorithms, not a
controlled likelihood-only ablation.

**Contribution interpretation.** The learned core offers a compact,
fixed-depth way to adapt spatial filtering, with clear gains over
unstructured EM-GS and some gains over hard filtering in noisy regimes.
The plot does not establish universal superiority or isolate why any
particular comparator wins.

**Important scope.** The complete receiver equals its adaptive core
on all 54 conditions shown. No high-SNR recovery benefit is being
demonstrated by this plot.

**Likely question.** Why keep Sparse + EM in the comparison if it wins?
It is an informative structural counterpart using the same observations.
Its performance shows that the structural preference matters and prevents
an overstated claim about the learned or grid-free design.

**Sources.** Audited main and negative-SNR condition summaries, rechecked
against the learned-receiver plotted-values file. Numerical
values and plotting code are retained with the presentation source.
:::

## The learned gain depends on the channel regime

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.64\textheight,keepaspectratio]{assets/final_results_subgroups.pdf}
\end{center}
~~~

**Learning helps several noisier, richer-path cases; hard filtering can still win.**

::: notes
**Main point.** The path-averaged curves hide meaningful differences.
These contrasts show when the learned core improves over the matched
one-sweep HS-GS control.

**How to read the plot.** Rows give the path regime, columns give the
known reference strength, and panels fix SNR at zero and fifteen dB.
Each number is HS-GS NMSE minus learned-receiver NMSE, both in dB.
A positive number means the learned result has lower channel error;
a negative number means HS-GS has lower channel error. This is a
difference between condition scores, not a percent improvement.

Every cell uses the same 128 physical channels for both estimators.
The learned score averages its three separately scored fits. We do not
count this as 384 independent channels. The displayed differences are
descriptive; this slide does not show confidence intervals or establish
statistical significance for every small contrast.

At zero dB and a five-dB reference, the learned improvements are about
0.92, 1.86 and 1.59 dB for the two-path, four-path and random three-to-seven
path regimes. At twelve and twenty dB reference strength, it still
improves the four-path and random-path conditions, while HS-GS is
slightly better in the two-path conditions.

At fifteen dB, HS-GS is better in all two-path and four-path conditions
shown. The learned receiver improves the random three-to-seven path
condition at twelve- and twenty-dB reference strength by approximately
0.74 and 0.72 dB, respectively. It is worse by about 0.57 dB in that
same path regime with the weaker reference.

**Interpretation.** A small path count can make a hard low-rank model
particularly effective when the measurements are sufficiently informative.
Adaptive smooth filtering can help when useful and noisy modes are
harder to separate. This is a plausible explanation consistent with
the pattern; the heatmap alone does not prove that mechanism or isolate
the effects of filtering, stage count and learned relaxation.

**Likely question.** Does the controller always learn to turn off an
unhelpful filter? No. It learns from a finite distribution and predictive
loss. Its learned settings can remain suboptimal in some conditions.
The counterexamples here are part of the empirical result.

**Transition.** Next, we examine what adapting the controller adds,
then assess the separate high-SNR recovery mechanism.

**Sources.** The audited main comparison condition summaries
for SNR zero and fifteen dB. This is a re-expression of existing scores,
with no additional simulation or model fitting.
:::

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

**Sources.** Current merged manuscript, earlier component evidence;
compact-controller experiment, frozen protocol, summary and results,
with its original frozen protocol. The plotted data and source hashes are included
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

**Sources.** Current merged manuscript, final-test protocol, recovery
results and tables; frozen reliability figure values, table values
and independent validation records. Plot files preserve the numerical
data and source hashes.
:::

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

**Sources.** Audited learned-receiver comparison, plotted BER
values and protocol; current merged manuscript, Fair Comparisons and BER,
and Final Channel Error and BER. The compact chart replots existing
measurements and adds no simulation or fitted smoothing.
:::

## Complete online estimation time

~~~{=latex}
{\scriptsize benchmark: 153 settings, SNR 0--60 dB.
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
two separate timing runs in the comparison. The horizontal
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

**Sources.** matched GDAP comparison: frozen protocol,
complete-call timing audit, two timing windows and accuracy/runtime
table. The manuscript timing numbers are from its separate final
comparison table and Runtime and Remaining Limits section.
:::

## Accuracy and runtime trade-off

~~~{=latex}
{\small Lower NMSE and processing time are better. Bold marks the lower value.}
\begin{center}
\small
\setlength{\tabcolsep}{7pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{rrrrrr}
\toprule
SNR & \multicolumn{2}{c}{NMSE (dB)} & \multicolumn{2}{c}{p90 time (ms)} & Time saved \\
(dB) & Learned & Sparse EM & Learned & Sparse EM & vs. Sparse EM \\
\midrule
$-10$ & $-0.94$ & $\mathbf{-1.64}$ & $\mathbf{2.93}$ & $5.60$ & 47.6\% \\
$-5$ & $-5.15$ & $\mathbf{-5.87}$ & $\mathbf{2.91}$ & $5.63$ & 48.4\% \\
$0$ & $-10.05$ & $\mathbf{-10.86}$ & $\mathbf{2.99}$ & $5.86$ & 48.9\% \\
$5$ & $-14.80$ & $\mathbf{-15.45}$ & $\mathbf{3.04}$ & $5.73$ & 47.0\% \\
$10$ & $\mathbf{-20.04}$ & $-19.51$ & $\mathbf{3.01}$ & $5.73$ & 47.5\% \\
$15$ & $\mathbf{-25.62}$ & $-23.02$ & $\mathbf{3.02}$ & $5.06$ & 40.4\% \\
\bottomrule
\end{tabular}
\end{center}
~~~

**At negative SNR:** 0.70--0.72 dB higher channel error, about 48% less processing time.

~~~{=latex}
\vspace{0.15em}
{\scriptsize NMSE: mean of dB scores across 9 reference/path settings. Time: slower p90 of two runs, one CPU thread. Separate timing campaigns for negative and nonnegative SNR. Offline training excluded.}
~~~

::: notes
**Main point.** State the observed accuracy cost and runtime benefit together.
Sparse EM gives lower channel error in the noisiest settings. The learned
receiver takes less online processing time at the tested operating points.

**How to read the table.** Each row fixes SNR. The first pair of columns
reports NMSE in dB, where more negative is better. The second pair reports
complete online p90 time in milliseconds. The last column is
100 times (1 - learned time / Sparse EM time), calculated before rounding.
Bold marks the lower NMSE and lower processing time within each row.
The learned label means the complete receiver. It returns its adaptive
core throughout this SNR range, with no high-SNR recovery activated.

**What to say.** At -10 dB, Sparse EM achieves -1.64 dB NMSE, compared
with -0.94 dB for our receiver. Our receiver takes 2.93 ms instead of
5.60 ms at p90, a 47.6 percent reduction. At -5 dB, the NMSE values are
-5.87 and -5.15 dB, while the corresponding times are 5.63 and 2.91 ms.
That is 48.4 percent less time for an approximately 0.72 dB NMSE cost.
At 15 dB, the learned receiver gives 2.60 dB lower NMSE and takes 40.4
percent less p90 time than the tested Sparse EM configuration.

These are useful operating trade-offs. The table does not establish the
best possible accuracy-time frontier for either algorithm. Retuning the
Sparse EM iteration or regularization budget could yield other points.
It also does not prove a better asymptotic complexity order, a hard latency
deadline, or better BER. The separate BER slide addresses decoded bits.

**Accuracy protocol.** The NMSE values retain the focused comparison's
arithmetic mean of nine setting-level dB scores: three reference strengths
and three path regimes. They use 128 anchors per reference/path setting
and average scores from three separately trained receiver fits. These
are not ensemble channel estimates and are not the pooled-linear NMSE.

**Timing protocol.** Negative-SNR times come from a separate quick check
on saved observations. Two passes use disjoint slices of ten observations
per setting, for 180 physical cases per pass. Each pass times three frozen
receiver fits, Sparse EM and EM-GS separately, giving 900 calls per pass
and 1,800 total. Method and observation order are randomized. At each
negative SNR, each pass contains 270 receiver calls and 90 Sparse EM calls.
Each receiver call runs only one fit. Calls include initialization,
filtering, solves, routing and any activated recovery. They exclude offline
training, model loading, observation loading and BER decoding. Outputs
match archived estimates within the stated numerical tolerance.

Nonnegative rows are SNR-specific summaries of the existing full-grid
timing campaign. Each pass contains 81 receiver calls and 27 Sparse EM
calls at each SNR. Both campaigns use batch size one, one CPU thread and
double precision. The table takes the slower of the two p90 measurements
for each method and SNR. Cross-row changes should not be interpreted as
an isolated effect of SNR on runtime because the campaigns differ.

**Likely question.** Why can the receiver be faster while using learning?
It executes a compact ten-stage estimator. It still performs matrix
operations, but avoids online rank search. Sparse EM uses its own frozen
outer and inner iteration budgets. Equal observations do not imply equal
numbers of operations or equal time to reach the same estimation error.

**Sources.** The focused comparison's plotted-values CSV, both complete-call
timing logs, and the separate negative-SNR timing summary and protocol.
Exact table values and source hashes accompany the editable source as
accuracy_runtime_tradeoff.csv and accuracy_runtime_tradeoff_sources.json.
:::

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

## Backup: control ranges and filter bounds

For each user's current Hankel matrix $H$,
$$
s_H=\frac{\|H\|_F}{\sqrt q},
\qquad
\tau=s_H[0.001+\operatorname{softplus}(u)].
$$
$$
\beta=\operatorname{sigmoid}(w),
\qquad
\gamma_t=2\operatorname{sigmoid}(a_t).
$$

The shared controller outputs $(u,w)$; $a_t$ is learned separately per stage.

For **fixed $\tau$**,
$$
\|F_\tau(H)\|_F\le\|H\|_F,\qquad
\|F_\tau(H)-H\|_F\le\frac{\sqrt q\,\tau}{2}.
$$

These bound the filter's correction, **not channel error or full convergence**.

::: notes
**Main point.** The controls have explicit ranges and a signal-scale
normalization. The available bounds apply to specified component updates.

**Definitions.** The Hankel matrix has q singular values. Its Frobenius
norm divided by square root q is their root-mean-square scale.
Multiplying the dimensionless threshold by this scale makes tau track
the current signal scale. This is not normalization by the unknown
true channel energy. The implementation applies a numerical floor at zero.

The network outputs u and w. Softplus of u is log of one plus exp u,
evaluated stably. Adding 0.001 gives a positive relative threshold.
The sigmoid maps w into zero to one, so beta mixes the relaxed EM
estimate with its spatially filtered version. Beta near zero keeps
the relaxed EM result; it does not keep the previous stage unchanged.
The ten separately learned logits a-t set gamma between zero and two.
Gamma is shared across users and blocks at a given stage and is not
predicted by the controller. Initially gamma is one, beta is 0.1
and relative tau is 0.1.

**Why the bounds hold.** The singular-value filter is
sigma cubed divided by sigma squared plus tau squared. Each output
magnitude is no larger than its input. The amount removed from one
singular value is sigma times tau squared divided by sigma squared
plus tau squared. For fixed positive tau, this quantity is at most
tau over two, attained at sigma equals tau. Adding the squared
corrections across at most q singular values gives the displayed bound.
Antidiagonal averaging and beta mixing give a corresponding bound on
the channel correction.

These inequalities do not compare the estimate with the unknown
channel. A smaller matrix norm may remove useful signal. Likewise,
relaxed EM with gamma between zero and two decreases its quadratic
EM surrogate before filtering, but the filter can undo that decrease.
The input-dependent controller does not inherit a global
nonexpansiveness or convergence guarantee from this fixed-tau bound.

**Likely question.** Are tau and beta new mathematical concepts?
They are familiar threshold and mixing controls. The contribution
concerns their compact observation-trained selection inside this
specific Rician/Hankel receiver and its measured effects.

**Sources.** Current merged manuscript, Ten Estimation Stages and
What the Update Bounds Mean; implemented smooth filter and controller.
:::

## Backup: the eight controller features

$p_i=\sigma_i/\sum_j\sigma_j$; $\widehat p_k=\|g_{{\rm dc},k}\|_2^2/N$.

$$
\begin{aligned}
f_1&=e^{-\sum_i p_i\log p_i}/q,
& f_2&=p_1,
& f_3&=\sum_{\rm tail}p_i,\\
f_4&=\log(1+\rho),
& f_5&=\log(1+\eta_k),\\
f_6&=P/(2K),
& f_7&=\log q,
& f_8&=(t+1)/10.
\end{aligned}
$$

$$
\rho=\frac{\operatorname{mean}[(Z-|G_{\rm dc}S+B|)^2]}{v},
\qquad
\eta_k=\frac{v\,\operatorname{tr}[(SS^H)^{-1}]}{K\widehat p_k}.
$$

Tail: the smallest $\lceil q/2\rceil$ singular-value shares.

**Parameters:** 178 network + 10 step sizes = **188 adaptive**; +30 fixed = **218 stored**.

::: notes
**Main point.** Every feature is computed from available measurements,
known design quantities or the current estimate. No true path count,
angle or channel is supplied.

The singular values are ordered from largest to smallest. Divide them
by their sum to obtain p-i. These are singular-value shares, not
squared-value energy shares. The first feature is an entropy-based
effective rank divided by q. It describes how broadly the spectrum is
spread. The second is the leading singular value's share. The third
sums the shares of the smallest ceiling-of-q-over-two modes. With
N equals 32, the Hankel matrix is 17 by 16 and q equals 16, so this
tail contains eight modes.

The fourth feature measures the amplitude residual over the whole
received pilot block relative to known noise power. This block-level
feature is repeated for every user. The fifth combines noise power
with the trace of the inverse pilot Gram matrix, divided by K times
the current user's estimated power. Poor pilot conditioning can
increase the trace. This is an observable proxy, not the exact
covariance of the nonlinear estimator's error. Estimated power is
computed from the relaxed EM channel; the true channel norm is
unavailable.

The final three features supply pilot support, Hankel size and stage
progress. Stage t runs from zero to nine. Although some of these
values are constant within a particular experiment, they state the
context available to the shared controller. Numerical floors protect
divisions and logarithms.

One network, eight inputs to sixteen SiLU units to two outputs, is
shared across stages and users. The first layer has 128 weights and
16 biases; the second has 32 weights and two biases. This gives 178.
The ten separate gamma logits give 188 adaptive parameters. The
complete receiver also stores a fixed schedule with three values per
stage, adding 30. It selects one model for each block rather than
combining both predictions. Stored routing tables are receiver
settings beyond this neural-parameter count.

**Likely question.** Does 188 parameters mean negligible computation?
No. Inference also includes the Rician update, singular-value features,
linear solves and any refinement or recovery. Runtime must be measured.

**Sources.** Current merged manuscript, exact feature definitions and
parameter accounting; implemented adaptive model and training checks.
:::

## Backup: training splits and information controls

| Procedure | Input / withheld pilots | Purpose |
|:---|:---|:---|
| Current learned model | $30/9$ out of 39 | Train on predictive Rician loss |
| Earlier controller study | $21/9$ out of 30 | Historical component comparison |
| Classical rank search | $21/9$ out of 30 | Choose rank, then refit on all 30 |

- **Current deployment:** all 30 pilots; frozen weights.
- **Training:** 16,384 examples; 2,048 separate validation examples.
- **Optimization:** 20 epochs; batches of 32; Adam at $10^{-3}$.
- Select the checkpoint by equally weighted loss over **126 groups**.

Initializer and features use only input pilots; the target is withheld data.

::: notes
**Main point.** Three superficially similar pilot splits serve different
purposes. Keeping them separate prevents mistaken claims about the
deployment pilot budget or the scope of the ablation.

The current model trains on examples containing 39 pilot columns.
A changing random split puts 30 in the input set and nine in the
withheld set. Only the input subset enters the initializer, features
and ten-stage channel estimator. The loss evaluates the resulting
channel using the known withheld pilot symbols and reference, and
their observed magnitudes. Gradients update the controller and gamma
logits through the Rician predictive loss.

Training contains 16,384 examples and validation contains 2,048
separate examples. Half have independent three-to-seven paths per
user; the other half use shared path counts two, four, eight, twelve
or sixteen. Seven SNRs from minus ten to twenty dB and three reference
levels produce 126 validation groups. Selection averages their
withheld losses equally and includes the untrained checkpoint among
the candidates. There are three fits with different training seeds
using the same underlying data population. They do not represent
three independent training populations.

The fixed schedule uses the same training data, splits and budget as
the adaptive model. Training uses single precision; final testing uses
double precision. At deployment, all 30 available pilots are inputs:
there are no additional nine withheld observations and no online
weight updates.

The earlier controller experiment instead trained with 21 inputs
and nine withheld columns from 30, then evaluated with all 30.
Its historical results must remain separate from the current model.
Classical HS-GS also splits 30 into 21 and nine, but uses that split
to select a rank for the received block. It then restarts estimation
using all 30 pilots with the chosen rank.

**Information controls.** The simulator needs a true channel to create
observations, but the learned loss does not use it as a target.
Disjoint pilot columns have independent measurement noise conditional
on the shared channel and known design. The pilot matrix is screened
jointly before splitting, so the design subsets are not claimed to
be unconditionally independent. The label-free claim covers fitting
the learned estimator; it does not mean every later engineering
decision was chosen without simulated performance information.

**Likely question.** Does the training loss guarantee good channel NMSE?
No. Predictive likelihood, identifiability, channel error and BER are
different concepts. The last two are evaluated separately.

**Sources.** Current merged manuscript, Training Without Knowing the
True Channel; deployed training protocol, earlier controller protocol
and classical rank-selection procedure.
:::

## Backup: comparison budgets and the GDAP adaptation

| Method | Online computation in the focused comparison |
|:---|:---|
| EM-GS | Spectral start; 100 EM updates |
| HS-GS, GDAP, Fast GDAP | 16 ranks $\times$ 25 search updates; 100 final updates |
| Learned receiver | Frozen ten-stage adaptive model in this SNR range |
| Sparse + EM | Frozen condition-specific dictionary and solver budgets |

The three rank-based methods use the same **21/9 split**, Rician selection and one Hankel sweep.

Equal observations and information do not imply equal runtime.

::: notes
**Main point.** Distinguish shared information, matched control budgets
and actual computation.

All methods receive the same magnitudes Z, pilots S, reference B and
variance v. The classical rank-based methods share a first-21/last-nine
pilot split. Each selects its own rank from one through sixteen using
held-out Rician likelihood, with 25 updates per candidate. It then
restarts spectrally and refits on all thirty pilots for 100 updates.
The search is part of its online cost. Rank sixteen permits filtering
to be skipped. The highlighted HS-GS comparison uses one filtering
sweep, while the earlier paper also studied a four-sweep version.

GDAP is adapted to the affine multiuser measurement map: the reference
stays inside the magnitude, and each user's channel is Hankel-filtered.
The measurement step is an amplitude-gradient update with backtracking.
Fast GDAP also projects through a tangent space built from the previous
low-rank factors. These adapted methods are not a verbatim reproduction
of the original ISIT measurement system.

Fast GDAP's name does not guarantee lower complete runtime here.
For these small Hankel matrices, tangent operations and the common rank
search can offset a cheaper truncation step. Similar error curves do
not imply identical algorithms; their high-SNR results can differ.

The learned model amortizes its adaptation through offline training.
Sparse EM retains a frozen lookup of dictionary size, penalty multiplier
and inner/outer iterations. Neither is claimed to use the rank-search
budget of the classical controls. Its dictionary has 128 or 256 columns;
the diagnostic at zero and fifteen dB uses twelve outer and eight inner
steps, but that is not a universal setting for the full sparse policy.

**Likely question.** Is this an equal-time comparison?
The accuracy figures share observations and explicit algorithm settings.
The accompanying measured runtime supplies the cost comparison.
They are not constructed by forcing every estimator to exactly the
same elapsed time.

**Sources.** Frozen comparison and negative-SNR extension
protocols; focused learned-receiver figure documentation; grid diagnostic
setup; Zhang, Chen and Wei, ISIT.
:::

## Backup: what the sparse dictionary assumes

$$
G=A_DX,\qquad
\min_X\frac12\|A_DXS-(Q-B)\|_F^2+\lambda\|X\|_1.
$$

- Same observations, Rician update, reference and variance.
- Fixed spatial-frequency dictionary; a preference for few coefficients.
- No true angles, support, path count or channel norm supplied.

For this oversampled Fourier frame,
$$
A_DA_D^H=(D/N)I.
$$
Off-grid channels remain representable, potentially with more coefficients.

::: notes
**Main point.** The sparse method has a different regularization
preference, not privileged access to the true channel.

The dictionary provides a finite set of candidate spatial patterns.
The coefficient matrix X weights those patterns for each user. A complex
ell-one penalty favors representations using relatively few large
coefficients. It can suppress noise strongly, which helps explain why
it is competitive in noisy operation. This is a mechanism consistent
with the results, not a complete causal attribution of every gap.

The dictionary columns are unit-norm Fourier steering vectors. Because
the frame spans the N-dimensional channel space, any channel vector can
be represented. Off-grid paths can require a less sparse coefficient
pattern, so regularization can introduce approximation bias even without
an absolute representation barrier.

The controlled diagnostic changes only the dictionary origin while
keeping the observations, penalty and solver budgets fixed at each SNR.
It starts from a specially constructed on-grid channel population,
not the continuous-angle population used in the main benchmark.
The half-bin loss at fifteen dB is 0.1754 dB with a descriptive paired
interval [0.1426, 0.2073] dB. At zero dB the change is 0.0016 dB,
interval [-0.0019, 0.0052] dB.

These shifts do not explain most of the fifteen-dB gap to HS-GS or the
learned receiver, because both already outperform perfectly aligned
sparse estimation there. Conversely, sparse estimation remains better
at zero dB in this diagnostic. A claim that grid mismatch alone causes
the observed crossover would be unsupported.

**Likely question.** Can Sparse EM be dismissed for making more assumptions?
It uses a different prior with useful and limiting effects. HS-GS also
relies on structured propagation and array geometry. The scientifically
useful comparison is which prior and computation budget work in each
tested regime.

**Sources.** Adapted sparse-EM implementation and frozen policy; paired
separate dictionary-alignment diagnostic.
:::

## Backup: the algebraic starting estimate

For a repeated nonzero reference $b_n$, set
$$
c_n=g_n/b_n,\qquad y_{np}=\frac{Z_{np}^2-v}{|b_n|^2}-1.
$$
Then
$$
\mathbb E[y_{np}\mid G,S,B]
=2\operatorname{Re}(c_n^Ts_p)+|c_n^Ts_p|^2.
$$

- Fit the linear and quadratic coefficients as a real linear regression.
- For $K=3$: **6 channel coordinates + 9 nuisance coordinates**.
- Require rank 15, condition number $\le10^8$, and finite coefficients.

The resulting channel is a new start for EM refinement.

::: notes
**Main point.** Squared magnitudes yield a linear problem in an enlarged
set of coefficients, which supplies a different initialization.

**Derivation.** The conditional mean of a noisy intensity is
$\mathbb E Z_{np}^2=|g_n^Ts_p+b_n|^2+v$.
Subtract v, divide by the squared reference magnitude and subtract one.
Writing $c_n=g_n/b_n$ gives the displayed identity.

Expand the square. The resulting real design contains columns
$2\operatorname{Re}s_i$, $-2\operatorname{Im}s_i$, $|s_i|^2$,
$2\operatorname{Re}(s_i s_j^*)$ and
$-2\operatorname{Im}(s_i s_j^*)$ for each pair i<j.
For three users, there are six linear coordinates, three diagonal
quadratic coordinates and six cross-term coordinates: fifteen in total.
The least-squares regression treats the quadratic terms as nuisance
variables rather than enforcing consistency with a rank-one product.
The linear coordinates recover c, then multiplication by b gives g.

This initialization requires the design to have full column rank.
The implementation uses an SVD-based solve, checks its conditioning,
and rejects nonfinite results or a reference that is not repeated.
Constant-modulus fitting pilots make several design columns identical;
the current fifteen-column implementation then fails its rank check.
The Gaussian fitting pilots are distinct from the QPSK data symbols.

With correct calibration and full rank, the unselected linear estimator
is conditionally unbiased, and at zero noise it is exact in exact
arithmetic. Those statements do not transfer automatically to a later
filtered, refined and selected receiver. Ordinary least squares is also
not asserted to be minimum variance.

The recovery branch runs twenty Rician EM updates from this new start,
then applies the inherited final-filter rule and fitting-likelihood
acceptance. It replaces the whole channel estimate only when accepted.

**Sources.** Current reliability supplement, Intensity Regression:
Coefficients, Noise and Scope; implemented algebraic-start checks.
:::

## Backup: full-range channel-error comparison

~~~{=latex}
\begin{center}
\includegraphics[width=\textwidth,height=0.70\textheight,keepaspectratio]{assets/final_results_fullrange.pdf}
\end{center}
~~~

Across 153 settings: HS-GS **$-39.828$ dB**; complete receiver **$-38.620$ dB**.

::: notes
**Main point.** The full operating range makes the accuracy/computation
trade-off visible and avoids extrapolating from the focused noisy window.

**How to read.** Each panel fixes reference strength. The horizontal
axis is SNR from zero to sixty dB. Each point averages three path-regime
dB scores. Learned-family scores also average three frozen model fits;
there is no ensemble of channel predictions. Lower NMSE is better.
Straight segments connect measured settings, including the denser
transition measurements between twenty and forty-five dB.

These are the 153 original reference/path/SNR conditions of the
matched comparison, replaying the final test bank. The
negative-SNR extension belongs to the focused comparison and is not
included in this full-grid mean.

HS-GS with one sweep gives mean-setting NMSE -39.828 dB, versus
-38.620 dB for the complete receiver. Therefore the learned receiver
cannot be presented as the most accurate method on this metric.
Its newer slower-window full-pipeline p90 is about 4.46 ms versus
127.03 ms for HS-GS, including the latter's rank search. This is an
implementation- and host-specific trade-off.

The complete receiver also improves substantially over its adaptive
core in selected high-SNR regions, which motivated the fixed schedule
and recovery design. That does not prove learning is needed at high
SNR: the separately tested algebraic start is a strong classical option.

**Likely question.** Why keep the shorter plot in the main talk?
It resolves the noisy region requested for the presentation and shows
where the adaptive core operates. This full-range backup supplies the
remaining regimes and makes their different behavior explicit.

**Sources.** audited full comparison summary and complete
timing table; plotted values retained with this presentation.
:::

## Backup: which study answers which question

| Study | Scope | Independent physical channels |
|:---|:---|:---|
| Earlier controller ablation | 126 settings; 21-input training | 4,032 |
| Final recovery test | 153 settings; 0--60 dB | 1,152 |
| Focused six-method comparison | 54 settings; $-10$--15 dB | 1,152 |
| Dictionary-alignment diagnostic | 0/15 dB; reference 12 dB | 128 |

Final and focused studies reuse channels across SNR; fits are scored separately.

Scores from different studies are not one common leaderboard.

::: notes
**Main point.** Different experiments answer different questions.
Sample counts and training contexts must remain attached to their results.

The earlier controller study compares matched fixed, adaptive and
recurrent alternatives and classical controls. The models were trained
with twenty-one input pilots and tested with thirty. Its 126 settings
and 4,032 main channel draws support that component comparison.
They are not the final receiver's deployment study.

The final recovery experiment uses thirty-pilot inputs and a new
wrapper selected before fresh testing. It has 153 settings and
19,584 coupled SNR cases, but only 1,152 independent channel/pilot/noise
anchors. The same standardized noise and physical channel are reused
at different noise scales.

The comparison replays that final bank for new GDAP controls
and adds a separately frozen negative-SNR extension. The displayed
minus-ten-to-fifteen-dB window contains six SNRs, three references and
three path regimes: 54 settings and 6,912 coupled cases on 1,152
independent anchors. It is an additional paired comparison, not a new
independent confirmation of the complete receiver.

The dictionary diagnostic uses 128 new channels with four paths per
user and reference strength twelve dB. The channel frequencies begin
on a 128-column grid. Only the estimator's dictionary origin changes;
the data do not. Results at zero and fifteen dB are conditional on
this designed population.

Three learned fits vary training seeds on the same data population.
They represent training variability, not three independent channel
populations. The displayed curves average their scores. Resampling
must preserve pairing across methods and reused SNR cases; treating
every case or fit as an independent channel would overstate evidence.

**Sources.** Earlier compact-controller protocol; current final-test
protocol; focused comparison documentation; grid-diagnostic setup.
:::
