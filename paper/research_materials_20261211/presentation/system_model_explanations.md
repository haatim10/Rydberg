---
title: "System model: presentation explanations"
subtitle: "Speaking notes, definitions and likely questions"
author: "Abdullah Haatim"
date: "3 November 2026"
documentclass: article
papersize: a4
fontsize: 11pt
geometry:
  - margin=22mm
colorlinks: true
---

These notes follow the slide numbers in the accompanying Beamer presentation.
The main slide contains the key point; these pages provide the fuller explanation.


\newpage

# Slide 1: Title and research aim

In this work, I study how to estimate a complex wireless channel
from noisy magnitude measurements at a Rydberg array. The key
opportunity is that channels with a small number of propagation
paths have spatial structure. I investigate how to incorporate
that structure into Rician channel estimation, how to adapt the
filtering without true-channel training labels, and how recovery
checks can address selected failure cases. I evaluate the resulting
receiver through channel-estimation error, bit-error rate, and
computation, and compare where each structural approach helps.

\newpage

# Slide 2: Rydberg array measurements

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

\newpage

# Slide 3: Pilot symbols and channel estimation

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

\newpage

# Slide 4: The observation model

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

\newpage

# Slide 5: Propagation paths form the channel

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

\newpage

# Slide 6: The known reference supplies phase information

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

\newpage

# Slide 7: Gaussian field noise gives Rician magnitudes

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

\newpage

# Slide 8: Likelihood scores a candidate channel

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

\newpage

# Slide 9: SNR and reference strength use different denominators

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

\newpage

# Slide 10: Simulation assumptions and shared information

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
November 2 focused-comparison documentation and frozen GDAP comparison
protocol, including the negative-SNR extension.

\newpage

# Slide 11: Channel error, decoded bits and processing time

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
November 2 comparison protocol, scoring implementation and timing summary.

\newpage

# Source guide

The observation and channel models, noise convention, likelihood and
normalization follow the current manuscript, *Channel Estimation for
Rydberg Arrays With Learned Filtering and Recovery Checks*, especially
the sections “Signal Model” and “How the Receiver Is Tested.”

The focused comparison setup and scoring follow the audited November 2
comparison records. The diagrams of path components, reference interference
and Rician densities are analytic teaching illustrations. They are not
additional receiver-performance experiments.

The three illustration plots have editable vector exports and numeric data
in the source bundle. Their chosen constants and formulas are recorded in
the illustration metadata and generator.
