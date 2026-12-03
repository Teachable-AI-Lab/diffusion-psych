# Open issues for the user

Status 2026-12-02. Each issue gives my default (what I am doing until told otherwise).

## 1. No human data exists for the naturalistic versions of these designs (biggest risk)
The original human data (Medin & Schaffer, Hayes-Roth, Smith & Minda, SHJ) were collected on simple
artificial stimuli. When we re-instantiate the designs in photographs, the model can be compared with those
human results only at the level of *structure*: the same item ordering and effect directions, on the
assumption that the effect is driven by the category structure. A reviewer will ask: "do humans show these
effects with *your* stimuli?" Options:
- (a) Structure-level comparison only (Spearman on item means vs the original human data, plus effect
  directions). This is the CogSci-26 template and can be done now.
- (b) Add a small online human replication (Prolific, about 30-50 people per design, 20 minutes) on our
  photographs. This makes contribution (1) a real dataset with human norms. It needs IRB, which is your
  call or Chris's: an existing lab protocol for categorization tasks may already cover it.
- (c) For natural categories (phase 2), use public human data: CIFAR-10H (Peterson et al. 2019) and the THINGS
  typicality norms (Hebart et al.). Nosofsky's rock categories have an OSF link (osf.io/w64fv); its contents
  are not verified yet.
**Default:** (a) now, with (c) for phase 2. I recommend (b) if an IRB protocol exists. It is the change most
likely to turn "cool" into "accepted".

## 2. Prior art (docs/PRIOR_ART.md)
No paper found that tests a diffusion or score-based model against classic human categorization data.
The closest papers are your own arXiv 2609.13047 (MNIST, no human data); Jaini, Clark & Geirhos ICLR 2024
(generative classifiers: shape bias and error consistency vs humans); and Tartaglini, Vong & Lake CogSci 2021
(SHJ from pixels with CNNs and ALCOVE). Battleday et al. 2020 is the natural-image prototype/exemplar
baseline. CORRECTION (Opus review, 2026-12-02): the "KDE = GCM" link is NOT new. GCM is a kernel-density classifier
(Ashby & Alfonso-Reluga 1995; Jäkel, Schölkopf & Wichmann 2008), bandwidth moving behaviour between prototype and
exemplar is in Rosseel 2002 and the varying-abstraction model (Vanpaemel & Storms 2008), and the ideal denoiser
being a KDE is standard (Kadkhodaie et al. 2024; Kamb & Ganguli 2024). The paper cites these and claims only
the *trained network*'s behaviour. We still need a manual check of the CogSci 2024-26 proceedings and the
Re-Align and CogInterp workshops.

## 2b. Design review outcomes (Opus adversarial review, 2026-12-02)
- Salience (top risk): background and camera change every pixel, while object size changes a small patch. A pixel
  density classifier will lean on the salient factors, and human data came from stimuli of equal salience.
  Done: abstract dimensions now use object factors only (background is always nuisance; camera is kept only in
  sm98, pending the pilot); counterbalancing is a cyclic Latin square with balanced polarity. To do: the salience
  pilot (rule1d_<factor>: trials to criterion per factor). Any factor whose trials to criterion are more than 2x
  the median is dropped or re-paired.
- Saturation: per-photo p(c|x) is near 0/1, so the main response is the proportion of 32 fresh test photos
  classified as each category, as with human choice proportions. The softmax is kept as a secondary measure.
  The sigma range sets the scale of the log-likelihood, so it is effectively a temperature. It is a registered,
  fixed setting, not fitted.
- Canonical vs varied: the originals show the same stimulus every time, so a "canonical" condition (one fixed
  photograph per item) is the faithful replication, and "varied" (fresh photographs) is the naturalistic regime.
  Study and test pools are disjoint halves of the held-out photographs.
- Free parameters (lr, k, n_noise, sigma range, n_sigma, params): chosen ONCE on the rule1d calibration task (never
  on a reported design), then frozen and registered in docs/REGISTRY.md.
- Claim C3 "Smith & Minda transition = generalization-then-memorization" is DROPPED as stated: those dynamics are
  over epochs on a fixed set. The transition is also fit by exemplar models with growing sensitivity (Nosofsky &
  Zaki 2002). We now test what the noise band predicts (exceptions are carried by low-noise terms) as a
  mechanism, not as a novelty claim.
- Most likely failure: SHJ Type II < IV (needs selective attention; a pixel density has none). This pilot runs
  first. MS78 exp2 item 7 > 4 and the early below-chance exceptions in SM98 are next most fragile.

## 3. "Naturalistic" = real photographs of physical objects (MPI3D-real), not everyday object categories
MPI3D-real gives real camera images with exactly the physical dimensions of Medin & Schaffer (form, size,
color, position) and 1M images, but the objects are simple 3D-printed shapes. Everyday categories (dogs,
chairs) come in phase 2 (basic level, typicality) with a pretrained ImageNet diffusion model. I avoided
text-to-image-generated stimuli on purpose: a diffusion learner tested on diffusion-generated images is
circular. **Default:** MPI3D-real for the classic designs, natural images for basic level. Tell me if you
meant everyday objects throughout.

## 4. "Development" = unsupervised pretraining on the whole stimulus world, then trial-by-trial lab learning
The developed model has seen every factor combination (unlabeled), just as adults have seen colored shapes
before. Only the labels are new. Test photographs are drawn from a 10% split that was held out of
development. Lab learning = k gradient steps per trial. The learning rate and k are fixed once across all
experiments; CogSci-26 retuned alpha per experiment, and a reviewer may flag that.

## 2026-12-03: DECISION NEEDED: taxonomy track failed T1 with pixel-space prototypes
The ImageNet-subset model (runs/taxo_dev, 30k steps) read out by the same mode learner gives superordinate .58,
basic .35, subordinate .22 (chance .50/.25/.125), flat across noise levels (REGISTRY T1 outcome). The same
limitation shows on MPI3D-varied: prototypes compared in pixel space do not generalise across photographic
variation. Proposed change (one principle; needs approval before any run): compute the kernel distances in the
denoiser's bottleneck features at each noise level (the 8x8 U-Net activations), where 2609.13047 locates the
abstraction; everything else in R6-R10 unchanged; validate on rule1d-varied and T1 before any reported design.
Alternatives: (a) a pretrained ImageNet diffusion model's features (larger, stronger; adds an outside model);
(b) drop the everyday-objects track and keep MPI3D canonical only.

## 2026-12-03: DIAGNOSIS: the reported learner is a nearest-trace lookup (explains flat SHJ, base-rate failures)
Interim canonical results (docs/RESULTS_main.md): item-level gradients replicate (MS78 exp1/exp2 rho .91/.91, HR77
classification .73 / recognition .78, HV76 3/3, CF82 5/5), but SHJ types I-VI learn at almost the same rate
(errors 17.5-20.1; II < IV fails as predicted, and even I vs VI is small), GB88 and ME88 base-rate effects fail,
the never-seen HR77 prototype is not classified best, SM98 exceptions are above .5 early.
scripts/diag_structure.py (results/diag_structure.json; 8 stimuli from 3 binary object factors, 4 participants x
10 factor triples): (1) the representation carries weak dimensional structure: d^2(H=3)/d^2(H=1) = 1.4-1.85 across
usable levels (additive code: 3); bottleneck features 1.6-1.8. (2) The kernel discards it: a one-dimension
neighbour is down-weighted by 102 (sigma 10) to 65,000 (sigma 1.46) nats relative to the best-matching trace,
because the bandwidth is the per-pixel MMSE variance while distances sum over 12288 dimensions. Every usable level
therefore gives all weight to the nearest stored trace; types differ only through which items get confused.
Decision for the user (no change made; each option is one principle):
(a) per-dimension bandwidth (kernel on mean squared distance, d^2 / (D v)): parameter-free, makes neighbours
    count; equivalent to an effective dimensionality of 1, needs justification;
(b) bottleneck-feature kernels (same option as the taxonomy track), with the bandwidth from the feature-space MMSE;
(c) keep the learner and report it honestly as a nearest-exemplar model that captures item gradients but not
    structure-driven effects (SHJ, base rates), alongside the baselines that fail the same checks.
