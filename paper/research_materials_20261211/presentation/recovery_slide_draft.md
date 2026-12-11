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

**What to say.** First choose one ten-stage model. At nominal SNR up to
and including 30 dB, use the adaptive controller. Above 30 dB, use the
learned fixed schedule. These are alternative starts; we do not run both
and choose using the true channel. The fixed schedule stores one gamma,
relative tau and beta per stage. Its absolute threshold still scales
with the current Hankel matrix.

The routing SNR is $s=10\log_{10}(K/v)$, using the supplied noise variance
and the model's expected signal-power normalization. It is not the
unobserved realized channel SNR. Reference strength is computed from the
known reference field.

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

**Acceptance.** Replace the entire channel estimate only if the
alternative is valid, finite and improves the mean fitting Rician
negative log-likelihood by more than $10^{-12}$. Otherwise retain the
incumbent exactly. This protects the computed fitting score; it does not
guarantee lower true-channel NMSE, lower BER or improved fit to new data.
All attempted recovery work belongs in the online runtime.

**How this affects the contribution claim.** Recovery is a separate
wrapper targeting selected high-SNR, weak-reference failures. It cannot
explain improvements in the minus-ten-to-fifteen-dB comparison, where the
complete receiver is exactly the adaptive core. Present its benefit only
with the relevant recovery ablation.

**Likely question.** Does the receiver know when its channel estimate is
wrong? It knows its residual and likelihood on the observed pilots.
The true channel is unavailable, so those checks provide limited
observable evidence rather than a true-error certificate.

**Transition.** We can now compare the methods under shared observations,
then separate the learned-core results from recovery and runtime results.

**Sources.** Current merged manuscript, complete-receiver and recovery
sections; frozen inference policy and the algebraic-start implementation.
:::
