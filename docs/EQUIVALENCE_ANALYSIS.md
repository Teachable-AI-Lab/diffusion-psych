# Cobweb <-> diffusion equivalence for SM98: what carries the effects, and the matching knobs (2026-12-04)

## 1. Which Cobweb produces the SM98 phase change
2609.13047 maps diffusion onto CONTINUOUS Cobweb (Gaussian prototypes; tree depth <-> noise level). The published SM98
phase change comes from DISCRETE Cobweb. Cobweb's own scripts, unchanged (P(correct), exceptions by segment):
- discrete, alpha 2 (paper; job 4926000): .36 .34 .34 .42 .47 .51 .53 .55 .56 .57; prototypes .77 -> .98, standards .71 -> .96.
- continuous, alpha .01, default prior_var (script as is; job 4937999): .89 .90 .99 ... .99 (pure exemplar).
- continuous, prior_var .23: .48 .49 .64 .67 ... .71; prototypes .74-.81 = standards .73-.81.
- continuous, prior_var .6: .32 .32 .40 .42 ... .44 (pure prototype, never transitions); prototypes .86-.89 > standards .84-.86.
prior_var moves continuous Cobweb along the prototype <-> exemplar axis, but at no setting does it TRANSITION over
learning: a continuous node's variance is s^2 + prior_var, with no dependence on its count. Discrete alpha is a
pseudo-count, (n + alpha) / (n + V alpha), so a sparse node is diffuse and sharpens with exposures - that is the
transition.

## 2. Representation (scripts/equivariance_sm98.py, job 4937863; 16 participants x 64 photos of all feature combinations)
Cobweb's features score 1 on additivity, equivariance, prototype-most-central, typicality and exception-toward-other.
| space | additive | equivariant | proto central | typicality | exc -> other |
|---|---|---|---|---|---|
| pixel / Tweedie mean (any sigma <= 2) | .13-.16 | .06-.07 | .19-.25 | .24-.29 | .34-.38 |
| dccg modes t200 / 400 / 600 (our learners) | .10 / .09 / .00 | .04 / .04 / .00 | .22 / .12 / .12 | .24 / .15 / -.08 | .34 / .44 / .16 |
| denoiser bottleneck sigma .2 / .5 / 1 | .40 / .34 / .25 | .21 / .16 / .09 | .78 / .53 / .56 | .64 / .58 / .50 | .47 / .47 / .34 |
| RCG MoCo-v3 rep / RCG x0hat t200 | .18 / .14 | .18 / .13 | .28 / .22 | .31 / .27 | .53 / .53 |
| SD-VAE latent | .17 | .08 | .47 | .47 | .47 |
(chance for "proto central" = 1/7 = .14). In pixel and mode space, which all learners R10-R17 used, Hamming distance
barely predicts distance and the prototype is not central: no central tendency (prototype = standards, as observed) and
no family-resemblance pull on the exception. Position features saturate (once the object moves, further changes add
little). The denoiser's own bottleneck at low noise is the most Cobweb-like space; still far from separable.

## 3. Knob map
| Cobweb | diffusion counterpart | controls |
|---|---|---|
| attributes (separable features) | representation space; measured by additivity/equivariance | central tendency, family resemblance |
| tree depth | noise level t | granularity |
| prior_var (continuous) | concept variance + sigma_t^2 (Gaussian smoothing) | static prototype <-> exemplar position |
| alpha (discrete pseudo-count) | count-dependent smoothing: a concept seen n times is read at sigma^2(n) = sigma_0^2 kappa / (n + kappa) (posterior on its mean with kappa prior pseudo-observations) | WHEN the transition happens |
| weight_attr | per-feature weighting / stimulus calibration (R17) | salience balance |
| max_nodes | concepts expanded | breadth of the read-out |
