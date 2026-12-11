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
