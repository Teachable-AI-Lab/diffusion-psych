# Procedure fidelity: human training regimes vs dpsych/procedures.py (mode learner, R6/R7)

Status 2026-12-02. Reviewer pass only; no code was run. "(verify)" = detail from memory of the original papers
(PDFs in ../cobweb-psych-src/experiments/*/paper/) that must be checked before it goes in the paper.

## 0. Finding that dominates everything else: canonical + mode learner = verbatim lookup

With R7 canonical (one fixed photo per item) and modes.py, a re-presented photo is answered by exact retrieval.
Prototypes use fixed shared noise draws (modes.py l.40), so a repeat has d2 = 0 to its own trace. Then at the finest
level, log p_s(x|studied) >= -0.5 d log(2 pi v_min) - log N. That beats every coarser level by about
0.5 d log(v_s/v_min) (d = 12288, so thousands of nats), because the MMSE v_s grows with s. The level weights become
one-hot on the finest level, and p(c|x) becomes one-hot on the label stored with that photo. Consequences, by inspection:
- SHJ: every type is perfect from the second presentation onward, which erases the I < II < ... < VI ordering.
- SM98: the exceptions are correct from block 2, so there is no prototype-to-exemplar transition.
- MS78: all old items reach p = 1, so 10 > 6 and "15 least accurate old item" (exp 1) become ties, and 7 > 4 (exp 2; both old) does too.
- HR77: old 1- and 2-transform items reach 1.0 while the novel prototype stays below 1. That reverses the central-tendency signature.
- GB88: each test pattern returns that pattern's own label frequencies.

Cheap check: canonical shj_type6, 2 blocks; the prediction is 100% on second presentations. Humans never behave this way. They made errors
on old MS78 items after reaching criterion, and they need many blocks for SHJ VI. So every fix below that touches memory
precision (P1) comes first.

## 1. Cross-cutting elements (all designs)

| Human element | procedures.py now | Matters? | Mapping for the mode learner | When |
|---|---|---|---|---|
| Stimulus viewed for a few s (self-paced), encoded imperfectly | photo encoded perfectly at every level, deterministically | Yes, see Sec. 0 | **Glimpse encoding**: one exposure = an observation at perceptual noise sigma_p; the trace keeps levels s >= sigma_eff only. Repeats of the same photo average their glimpses: sigma_eff = sigma_p / sqrt(n) (the mean of n iid glimpses is x0 + (sigma_p/sqrt(n)) eps, exact). This yields growing exemplar sensitivity with repetition (the Nosofsky & Zaki 2002 account of SM98), derived rather than fitted. **+1 param** sigma_p, set from the developed model: the largest grid level at which every object factor is still decodable (>= 95%, nearest class mean on development photos) from m_s. | Now |
| Respond, then feedback with the correct label | classify before study; true label stored | Correct | Right/wrong feedback in a 2-way task implies the label; equivalent | - |
| Discrete choice per trial; humans probability-match (graded proportions) | argmax with random tie-break (R2) | Yes for GB88; mild elsewhere | Choice ~ Categorical(p(c\|x)) (Luce rule, temperature 1, because the posterior is Bayesian); argmax secondary. Parameter-free; needs an R-entry amending R2. | Now |
| Confidence ratings (MS78: per-item A-confidence; HR77: 1-2 confidence) | posterior saved | Only ranks are compared | Rating = P(A\|x) (signed scale) or max_c p (unsigned); compare by Spearman only, which is invariant to monotone maps, so **no params**. Do not fit cut-points. | Now (docs) |
| Recognition old/new + confidence | recognize() = level-weighted log p_s(x\|studied) | HR77 | Familiarity, compared by rank. A signal-detection criterion would add a param; avoid it. | - |
| Forgetting / interference across trials | none | SM98 timing, HR77 freq-1 items | **Trace diffusion**: a trace of age a (trials or minutes) acts at sigma_eff^2 + kappa a. Fine levels go first, which predicts that prototypes resist forgetting better than exemplars (Posner & Keele 1970; Homa et al. 1973 (verify)). **+1 param** kappa. | Later (sensitivity only) |
| Attention, fatigue, rule hypotheses | none | SHJ II vs IV (ISSUES 2b) is attention, not procedure | Model property, out of scope here | Never (procedure) |
| No learning at test | test_items never calls study | Correct | - | - |

Note: the current learner is order- and epoch-invariant. Duplicating every trace leaves every quantity unchanged
(lse subtracts log N). Epoch counts and simultaneous-vs-sequential study are therefore currently irrelevant. With P1 they
matter through n.

## 2. Per design

### MS78 exp 1 / exp 2 (Medin & Schaffer 1978; N = 32)
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| Geometric forms on cards, the same card each run, self-paced (verify) | canonical = one photo | Correct, but needs P1 (Sec. 0) | Now |
| Runs of 6 (exp 1) / 9 (exp 2) items in random order; criterion 2 (exp 1) / 1 (exp 2) errorless runs, max 20 / 16 | identical; the criterion uses the learner's own trial errors | Correct | - |
| Correction procedure | none | None reported (verify); not needed | - |
| **5-10 min distractor task** before transfer | immediate test | Moderate: it shrinks the old-new gap, and the human ordering was collected after the delay | Trace diffusion with Delta = 7.5 min (kappa per min); report kappa = 0 and the registered kappa | Later |
| Transfer of all items without feedback, choice + confidence (3-point? verify) | posterior + argmax, no feedback | Signatures use item ranks (CogSci-26 Spearman vs A-confidence) | P(A) vs mean confidence (Spearman); choice proportions vs human P(correct) | Now (docs) |

### HR77 (Hayes-Roth & Hayes-Roth 1977; 108 = 2 x 54)
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| Each card has a unique name and one of 3 hobbies; freq-10 items recur **with different distractors** | canonical fixes background and position for the participant, so freq-10 items are 10 identical photos; `extra["hobby_factor"]` is never read | Yes: it inflates freq-10 exemplar precision under P1 and drives recognition | Per presentation: background (hobby) uniform over its 3 values, exact horizontal within the quarter (name) redrawn; other nuisance fixed. Test items get fresh distractors (verify). Parameter-free | Now |
| Half the participants read prototype descriptions first; reported human data **aggregate both conditions** (CogSci-26 fn. 2) | only the no-info condition | Yes for prototype recognition (CogSci-26 Club-2 miss) | Simulate both, 54 each; description = one labeled study trial of each prototype photo before training (verify the description format); aggregate | Now |
| Either items: positive feedback for Club 1 **or** 2 | random club label | Small; within-participant consistency | Store the learner's own choice if it was a club; if it chose Neither ("wrong"), store a random club. Parameter-free | Now |
| 132 trials, no criterion; test on 28 items without feedback, classification + confidence, recognition old/new + confidence | matches; recognize() | Correct | Club-1 rating = P(1); recognition = familiarity, by rank | - |
| Freq-1 items seen once, about 66 trials before test on average | perfect memory | Yes for the prototype > 1-transform signature | P1 now; trace diffusion later | Now/later |

### SM98 exp 2, NLS (Smith & Minda 1998; N = 16)
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| Six-letter words on screen until response, same word each time | canonical one photo | Needs P1, without which no transition | Now |
| 40 shuffled blocks of 14 with feedback after each response; 10 segments of 4 blocks; the figure plots P(A) per item per segment from **trial responses** | identical, read from trial responses (more faithful than CogSci-26, which used probes after each segment) | Correct | Luce choice (P3), so segment proportions are graded as in humans | Now |
| 560 trials in one session: fatigue, interference | none | Shapes timing, not the direction of the transition | Trace diffusion over trials (later); fatigue never | Later/never |

### SHJ types 1-6 (Shepard, Hovland & Jenkins 1961; Nosofsky et al. 1994 replication)
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| 8 objects (shape/color/size), same stimulus each time | canonical | Needs P1, without which all types tie | Now |
| Nosofsky 1994: blocks of 16 (8 x 2), up to 25 blocks or 4 consecutive errorless sub-blocks; P(error) per block (verify) | 24 blocks of 16, no criterion | Equivalent if post-criterion blocks are scored as errorless (as Nosofsky did) | Score P(error) per block; optional early stop | - |
| N per type (verify; 120 total in 1994?) | 32 | Simulated N = human N rule (PLAN) | Set from source | Now |

### CF82 exp 1 (correlated / uncorrelated), exp 3 (Medin, Altom, Edelson & Freko 1982)
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| 9 verbal case descriptions of one disease, studied (possibly all at once for a fixed time (verify)) | 5 shuffled epochs of the 9 cases | None at present (epoch-invariant); with P1, n = 5 looks per case | - |
| Test: forced choice "which patient more likely has the disease", no feedback | familiarity comparison of the pair | Correct: typicality under one category = p(x\|category) = familiarity | - |
| Pair members may themselves be studied cases | per-participant case draw | With verbatim lookup a studied member always wins, which confounds the correlation effect; P1 removes this | Log whether each pair member was studied | Now |
| N per condition (verify) | 30 (cobweb-psych) | Simulated N = human N | Set from source | Now |

### CF82 exp 4
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| Classification learning of 8 patterns, Terrigitis vs Midosis, with feedback; criterion or fixed trials (verify) | 10 shuffled epochs | Old items at ceiling either way; the signature is on the new patterns | Use a criterion if the original did | Later |
| Transfer of 16 patterns, no feedback | identical | Correct | P(Terrigitis) by rank | - |

### GB88 (Gluck & Bower 1988 exp 1)
| Human | Now | Matters / mapping | When |
|---|---|---|---|
| 250 trials, symptom pattern, predict disease, correct disease shown | identical generator, nulls resampled | Correct | - |
| Test: "of patients **with symptom S_i**, what % had the rare disease?" (verify wording) | photo of S_i **alone** (1000), scored against true_p_rare = P(R\|S_i present) | **Mismatch**: the normative answer for 1000 is .0504/(.0504+.0252) = .667, not .5. The model can show spurious base-rate neglect | Estimate = mean p(Rare\|x) over the participant's own studied patterns with S_i = 1 (marginal, as the question asks), or keep 1000 and use .667 as the reference. Parameter-free | Now |
| Probability matching in choices | argmax | Yes | Luce choice (P3) | Now |
| N (verify; 20 now) | 20 | | Set from source | Now |

## 3. Development vs lifetime experience

Participants arrive with a lifetime of perception: shape, color, size and position are already separable,
familiar dimensions, and the experiments teach only new labels over them. The developed model matches this. It had
unsupervised exposure to the whole MPI3D world, every factor combination, and no labels. Lab learning then only
attaches labels to its existing prototypes (R6) and never trains the network. The mapping is justified because it separates perception
from category learning, as the original designs assume. Limits to state in the paper: (1) the narrow "lifetime" makes
dimension salience reflect pixel statistics (R4 pilot); (2) development may include the canonical photo itself, never
labeled; (3) HR77, SM98, CF82 and GB88 used meaningful verbal stimuli, so the mapping is structural only (ISSUES 1).

## 4. What the implementation already gets right

- Respond-then-feedback order (response computed before the trace is stored); tests never learn.
- MS78 runs, randomization, criteria and maxima exact; stopping uses the learner's own errors.
- HR77 frequencies (132 trials), Either/Neither items, 28-item test without feedback.
- SM98/SHJ curves read from trial responses; canonical repeats the same stimulus (MS78, SM98, SHJ).
- Base rates only through counts; no per-experiment fitting; counterbalanced realizations; new labels over pre-existing perception.

## 5. Prioritized implementation list

| # | Spec | Free param? | Protects |
|---|---|---|---|
| P0 | Run canonical shj_type6 for 2 blocks; confirm Sec. 0 (expect 100% on second presentations) | no | all |
| P1 | Glimpse encoding in `ModeLearner.study`: mask levels s < sigma_eff = sigma_p/sqrt(n), where n = prior study count of the same photo index (canonical) or 1 (varied). Masked levels drop out of `_level_logliks` for that trace (no -inf rows: renormalize per level over the available traces; a level with no traces gets weight 0) | +1 (sigma_p, set by the decodability rule, registered before use) | SHJ ordering, SM98 transition, MS78 effects 2-3 and 7>4, HR77 prototype advantage |
| P2 | GB88: query = mean p(Rare\|x) over the participant's studied photos with S_i = 1; also report 1000 against its own normative value .667 (S1) | no | GB88 base-rate neglect |
| P3 | Choices ~ Categorical(posterior) at train and test (seeded rng); argmax kept as a secondary field; new R-entry amending R2 | no | GB88 matching; graded MS78/HR77/SM98 proportions |
| P4 | HR77 canonical: redraw background (3) and exact horizontal within the quarter on every presentation and at test; use `extra["hobby_factor"]` | no | HR77 frequency x recognition dissociation |
| P5 | HR77 description condition (54 more participants; each prototype studied once with its label before training) and aggregate with no-info | no | HR77 prototype recognition / classification |
| P6 | HR77 Either feedback: store the learner's own club choice; random club if it chose Neither | no | HR77 Either items |
| P7 | Set n_subjects for SHJ, CF82 and GB88 from the original papers | no | inference validity |
| P8 | Trace diffusion: sigma_eff^2 += kappa * age (trials during learning; MS78 delay = 7.5 min); report kappa = 0 vs registered kappa | +1 (kappa) | MS78 delay; forgetting prediction (prototype > exemplar) |
| P9 | Paper text: rating and recognition mapped by Spearman only (monotone-invariant); no fitted cut-points or guessing | no | all rating comparisons |
