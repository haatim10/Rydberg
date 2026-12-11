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
construction; tcom_pilot_em_20261018/training.py, parameter-count assertion.
:::

## Training without true-channel targets

**Training example:** 39 observations = **30 inputs + 9 withheld**.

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
tcom_pilot_em_20261018/training_protocol.py and training.py, context30 arm;
sahure/math.py, Rician negative log-likelihood.
:::
