# SM98 prototype -> exemplar transition: adapted test and controls (2026-12-04)

User 2026-12-04: "My goal is just to figure out this effect, do what needs to be done"; "go in on all of the effects";
"It may also be that Smith + Minda has a poorly designed experiment and we need to ADAPT the test to what we're doing
such that we can show the same effect. Make sure that our experimental controls are thorough!"

## What produces the effect (established; REGISTRY R16-R18, docs/EQUIVALENCE_ANALYSIS.md)
Cobweb's own SM98 (alpha 2, max_nodes 100) shows it; its tree is root -> two feature clusters (each category's six items +
the OTHER category's exception) -> leaves, constant over learning. Three ingredients reproduce it on Cobweb's features
without Cobweb's tree (scripts/sim_r18e_sm98.py: .32 .33 .38 .42 .46 .49 .51 .53 .55 .56 vs Cobweb .36 .34 .34 .42 .47
.51 .53 .55 .56 .57; prototypes .78 > standards .73 early):
1. per-ATTRIBUTE count smoothing toward a uniform prior over the attribute's values (alpha; continuous form
   [sum_i K + kappa p0] / (n + kappa)) - the penalty on a sparse concept compounds over attributes;
2. mass-weighted read-out p(c|x) ~ n_c p(x|c) (Cobweb's many-leaves vote; a diffusion denoiser's mixture weights);
3. concepts formed over features + label (Cobweb trains on the label as an attribute) - helps, not essential.
On single photos it fails (exceptions .66-.70 early in every space tested): the representation does not split into the six
features (additivity <= .40), so the prior pull acts once per image instead of once per feature.

## Adaptation (stimulus, keeps SM98's abstract design exactly)
Smith & Minda's stimuli were six-letter nonsense words: six SEPARATE slots, each binary. The naturalistic counterpart is a
six-slot photo array: slot k shows one of two photographs. Distances add exactly across separate slots, so slots are
attributes for any image model, and each tile is an in-distribution single-object photo for the diffusion model.
Items, categories (A: 000000 ... 111101; B: 111111 ... 000100), 40 blocks, 10 segments, 16 participants unchanged.

## Controls (each reported next to the main result)
Positive / mechanism
- C1 Cobweb itself on the abstract codes (reference curve; done, job 4926000).
- C2 our learner on the ground-truth binary codes (mechanism without images; done: .34 .37 .44 ...).
Design (from the original study)
- C3 linearly separable condition of Smith & Minda Exp 2 (no exceptions): no transition predicted; prototypes still
  above standards. Needs the LS item set from Smith & Minda (1998) Exp 2.
- C4 category labels shuffled across items (same stimuli and schedule): no category learning, no transition.
Ablations (remove one ingredient, everything else fixed)
- C5 kappa -> 0 (no prior pull): exceptions correct from the start.
- C6 no mass weighting: transition flattens (step 1d: rises from segment 2).
- C7 no label in concept formation.
- C8 one attribute per whole image instead of per slot (the single-photo failure, same stimuli).
Stimulus / representation
- C9 slot salience balanced (each slot's two photos one unit apart) and reported unbalanced (raw distances).
- C10 feature-to-slot and value polarity counterbalanced across participants (Latin square, as all designs).
- C11 representation: developed model (pixel and bottleneck), pretrained model, and an UNTRAINED (random-weight) network
  of the same architecture - the effect must not come from pixel arithmetic alone.
- C12 measure: Cobweb's per-segment predicted probability for all items (probe without learning) AND training choices
  (as humans), so the comparison with the Cobweb figure is like for like.
Sensitivity (reported, never selected on)
- kappa in {1, 2, 4, 8, 16} (kappa = 2 alpha = 4 is the registered value); hierarchy grid x {0.5, 1, 2}.

## Literature check (2026-12-04; Sonnet agent, SM98 full text http://matt.colorado.edu/teaching/categories/sm98.pdf)
- SM98 Exp 2 (our design): 6-D, 7 items/category, 40 blocks = 10 segments, N = 32 split LS / NLS (16 each); NLS item sets
  match dpsych/designs.py exactly. Result: prototype model wins early, exemplar sensitivity rises over segments (r = .86);
  "profound improvement on the prototypes without any improvement on the exception items" for > 200 trials. Whether early
  exceptions are literally below .5 is not stated as such ("misclassified"); Smith et al. 1997 report 23% correct for the
  prototype-fitting subgroup. Our pass criterion should therefore be: exceptions flat (no gain) while prototypes improve,
  and below .5 early - both reported.
- LS item sets (Exp 2, Appendix A): A 000000 010000 100000 000101 100001 001010 011000; B 111111 111101 110111 101110
  011110 101011 010111. -> control C3.
- Exp 3: 4-D, 4 items/category (Medin & Schwanenflugel 1981 structures), 70 blocks of 8: "the exemplar model dominated
  even early" -> control C13 (same learner must show NO prototype phase on the small 4-D structure).
- Exp 4: line-drawn bugs, 4-D and 6-D NLS: the same signature with pictorial stimuli.
- Critiques to control for: Nosofsky & Zaki 2002 (response rule: deterministic vs probabilistic responding confounds the
  prototype advantage) -> C14 report both the posterior (probability matching) and a response-scaling variant;
  Palmeri & Flanery 2001 ("classify like the previous stimulus" strategies mimic prototype fits) -> C15 report trial-order
  (sequential) dependence of responses.
- Alternatives (weaker data availability): Minda & Smith 2001 (prototype model always better; not a shift study); Homa,
  Sterling & Trepel 1981 and Posner & Keele 1968/70 (prototype-distortion; designs not verified).

## Model sizing and protocol checks
- S1 generalisation regime of the developed model: held-out vs development denoising loss per noise level; nearest
  development photo to generated samples.
- S2 scale grid matched to each experiment's stimuli (from one-feature distance to category merge), not a fixed T_GRID.
- S3 stimulus scale (object size in the 64 x 64 frame) and, for slot arrays, one in-distribution tile per slot.
- S4 simulated N = human N per condition (SM98: 16 per structure), original blocks/segments, fixed seeds, contrasts on one
  GPU type.
