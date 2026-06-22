# TN-DiT v3: shared-stem routed tangent-normal diffusion

TN-DiT v3 is built around one claim: the denoising vector field does not need
the same amount of global computation at every noise level.

For data concentrated near a manifold, the low-noise score contains a strong
return-to-manifold component. At the opposite high-noise limit, the corrupted
distribution approaches a Gaussian and its score is dominated by a radial,
approximately linear field. The middle-noise regime is where class-dependent,
global rearrangement is most useful.

This motivates

\[
v_\theta(x_t,t,y)=v_N(x_t,t)+v_T(x_t,t,y),
\qquad \langle v_N,v_T\rangle=0,
\]

with a cheap local/radial path \(v_N\) and a low-rank global path \(v_T\).

## Shared patch stem

Both paths consume one strided patch embedding. The old full-resolution normal
CNN was removed. The local path now runs depthwise-separable FiLM blocks on the
small patch grid and decodes with pixel shuffle.

Its output is

\[
v_N^{raw}=D_\theta(E(x_t),t)+a_\theta(t)\odot x_t.
\]

The second term is a time-conditioned linear radial field. It cheaply represents
the simple linear part of the denoising field and leaves the local decoder to
learn deviations from it.

For velocity prediction, the high-noise target approaches \(-x_0\), so a strictly
label-free high-noise path is unnecessarily weak. TN-DiT therefore uses
noise-gated label conditioning:

\[
c_N(t,y)=c_t(t)+s\left(\frac{t}{T-1}\right)^2c_y(y).
\]

The local path is effectively label-free near the low-noise manifold and becomes
class-aware only where high-noise velocity prediction needs a coarse clean-image
prior. This adds no extra backbone computation.

The same high-noise limit motivates a rank-\(R\) class prototype field:

\[
p_y=\sum_{r=1}^{R}a_r(y)P_r,\qquad
v_N^{raw}\leftarrow v_N^{raw}+
\left(\frac{t}{T-1}\right)^2p_y.
\]

For velocity prediction at large noise, \(E[v^\star\mid y]\) approaches a
class-conditional clean-image prototype. Four shared spatial atoms provide this
term directly with only \(O(RCHW+RD)\) parameters and no Transformer execution.

## Separable rank-K tangent chart

The global path applies a small DiT trunk to the shared tokens. It predicts
spatial coordinates for a bank of learned patch atoms:

\[
B_k(x_t,t,y)[i,j,:,:]=c_{ijk}(x_t,t,y)\,A_k.
\]

The tangent field is

\[
v_T^{chart}=\sum_{k=1}^{K}\gamma_k(x_t,t,y)B_k.
\]

Finite-rank charts are an inductive bias, not an assumption that natural images
have exactly rank-\(K\) velocity everywhere. A zero-initialized patch residual
therefore supplies a small universal correction:

\[
v_T=v_T^{chart}+R_\theta(h).
\]

The chart is explicitly regularized and remains available for geometric
diagnostics; the residual prevents approximation bias from dominating on real
images. The extra dense patch projection is only \(DCP^2\) parameters (about
9k in the CIFAR model), while routed steps still skip the complete Transformer.

## Exact realized-component orthogonality

The model removes the component of the raw local field parallel to the realized
tangent vector:

\[
v_N=v_N^{raw}-
\frac{\langle v_N^{raw},\operatorname{sg}(v_T)\rangle}
{\|\operatorname{sg}(v_T)\|^2+\epsilon}\operatorname{sg}(v_T).
\]

This is an \(O(CHW)\) projection, is AMP-safe, and exactly enforces orthogonality
between the two vectors actually added. It replaces the old per-forward Gram
solve over the complete predicted basis.

## Noise-routed training and sampling

Training uses a compact risk:

\[
\mathcal L =
\|v_N+v_T-v^\star\|^2+
\lambda_N w_N(t)\|v_N^{raw}-v^\star\|^2+
\lambda_T w_T(t)\|v_T-v^\star\|^2+
\lambda_B\|BB^\top-I\|^2.
\]

\(w_T\) is concentrated in the middle-noise regime and \(w_N=1-w_T\), with a
small floor. The auxiliary terms teach each executable path directly without
running the model multiple times.

During sampling, the Transformer is skipped in configurable high- and low-noise
intervals. The tiny offline configuration uses the cheap path for 65% of the
denoising steps; larger-data configs keep more conservative thresholds.

## Claims that still require experiments

The architecture guarantees structural orthogonality, fewer parameters, and a
lower routed latency under the configured schedule. It does not mathematically
guarantee lower FID than a DiT. Quality superiority must be established against
the same-parameter baseline with identical data, optimizer, prediction target,
sampling steps, guidance and random seeds.
