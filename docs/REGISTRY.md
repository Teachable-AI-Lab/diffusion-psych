# Registry of fixed settings and pre-registered rules

Everything here is fixed BEFORE any reported design is run. A change needs a measured weakness plus one principle,
a new entry with a date, and validation on held-out participants.

## R1 (2026-12-02): development model
EDM U-Net, ch=96, pixel space 64x64, unconditional (null token), 60k steps (cut from 100k on 2026-12-02 before any
reported run: loss flattening, .0198 at 3k -> .0119 at 18.6k; saves ~1 day of queued segments), batch 128, lr 2e-4, EMA 0.9995,
on the 80% development split of MPI3D-real (data.HOLDOUT_FRAC = 0.20, SPLIT_SEED 20261202).

## R2 (2026-12-02): response estimator (not tuned)
ELBO with weights dlog(sigma)/sigma^2 on a log grid sigma in [0.01, 20]: 24 points at test, 12 for responses during
training; n_eps 1 (changed from 2 on 2026-12-02 before any result: averaging over 32 photographs dominates the
estimator noise and halves the cost); shared noise across labels; scored in fp32. Primary response = proportion of 32 fresh test
photographs classified as each category (argmax, random tie-break); the softmax posterior is secondary.

## R3 (2026-12-02): lab-learner calibration on rule1d only (scripts/calibrate.sbatch)
Grid: params=all with lr {3e-4, 1e-3, 3e-3}; params=emb with lr {1e-2, 3e-2, 1e-1}; k in {2, 4}; SGD without
momentum; n_noise 16. Each setting: rule1d on the 5 object factors (color, shape, size, horizontal, vertical), 4
participants, 8 blocks of 8 trials, varied condition.
Pass: accuracy in blocks 3-4 (trials 17-32) >= 90% on the median object factor (each factor = mean over its 4
participants). Choice: among passing settings prefer params=emb (the developed model stays frozen; a concept is a
token), then the smallest lr*k. If nothing passes: stop and report. No exceptions.

## R4 (2026-12-02): salience pilot
At the R3 setting: rule1d on all 7 factors x 8 participants. Any abstract-dimension factor whose trials to criterion
(first block at >= 90%) exceed 2x the median over the object factors is dropped or re-paired before the reported
designs run. Camera stays in sm98 only if it passes.

## R5 (2026-12-02): order of reported runs
SHJ types II and IV first (the most likely failure), then MS78 exp1/exp2, HR77, SM98, then the remaining SHJ types.
Each design: simulated N = human N, both conditions (canonical = faithful replication, varied = naturalistic);
every participant reported.

## R6 (2026-12-02, user decision): lab learner = labels attached to the developed model's own prototypes
Measured weakness: gradient learning of new label tokens fails (debug pilots on rule1d, snapshot 12-16k: chance at
every lr; sigma diagnostic shows ~0 class evidence at high noise, i.e. the never-trained label pathway does not learn
from ~30 single-photo steps). Principle: 2609.13047 correspondence + CogSci-26 Cobweb inference, one to one
(dpsych/modes.py). Fixed, parameter-free settings: 12 noise levels log-spaced 0.05-10; prototypes = Tweedie means
averaged over 2 fixed shared noise draws; kernel bandwidth per level = MMSE of the developed model on 64 development
photos; level weights = softmax over levels of log p_s(x | studied); base rates enter through category counts.
R3 (gradient calibration) is retired for this learner; the token learner remains as a documented negative result.

## R7 (2026-12-02): conditions
canonical = faithful replication: all non-abstract factors fixed per participant, one photograph per item, items
differ only in the abstract dimensions (primary condition for comparisons with human data).
varied = naturalistic regime: fresh photographs with free nuisance on every trial (secondary; debug pilot on rule1d
shows object factors near chance, background ~.6: pixel-space prototypes are organised by scene-level nuisance).

## R8 (2026-12-02): imperfect perception (glimpse encoding), from the procedure-fidelity review
Measured weakness (docs/PROCEDURE_MAPPING.md sec. 0): with deterministic prototypes, a re-presented canonical photo
matches its own trace exactly, so the mode learner is a lookup table (SHJ types tie, no SM98 transition, all old
MS78 items at p = 1). Principle: perception is noisy; one exposure = the photo observed at perceptual noise sigma_p
with fresh noise (the diffusion forward process); repeated exposures of the same stimulus average to
sigma_p / sqrt(n); only levels above the probe's own noise are usable (dpsych/modes.py).
sigma_p is chosen ONCE by scripts/calib_sigma_p.py on rule1d (never a reported design): the coarsest candidate
(grid levels 0.05-1.456) at which one glimpse of each of two canonical stimuli differing in one object factor
supports >= 90% discrimination of fresh glimpses on the median object factor (4 participants, 16 test glimpses).
Rationale: the originals' stimulus values were chosen to be clearly discriminable. If none passes: stop and report.

## R2 amendment (2026-12-02): choices are sampled from the posterior (Luce rule, no temperature), replacing argmax.
Humans probability-match (Gluck & Bower); proportions over participants estimate the same quantity.

## R9 (2026-12-02): other procedure fixes (no new parameters)
gb88: the test presents all 15 patterns and the analysis marginalises over patterns containing S_i (humans judged a
symptom with the others unknown). hr77 canonical: hobby (background) and name (exact position within the quarter
band) are redrawn on every presentation, as in the original; everything else is fixed per participant.
Deferred (each adds a free parameter): forgetting / trace decay for delays (MS78 distractor), HR77
prototype-description condition, HR77 Either-feedback consistency.

## R10 (2026-12-02): Cobweb's inference rule, faithfully (replaces R6's softmax level weights)
Measured weakness: after R8, canonical SHJ type 6 still reached .90-.96 within 3 blocks (snapshot debug): in 12288
dimensions log-densities differ by thousands of nats across levels, so softmax level weights are an argmax onto the
finest matching level and one exposure gives a confident answer. Principle: CogSci-26 Cobweb inference, one to one:
level weights = positive PMI normalised to sum to 1 (PMI_s = log p_s(x | studied) - log p_s(x | 512 reference
development photos seen as glimpses)); label prediction per level = Laplace-smoothed kernel-weighted label counts,
alpha = 1 fixed for every experiment (CogSci-26 retuned alpha per experiment; we do not). Recognition = PMI-weighted
PMI. No other change.
R10 detail (same day, before any reported run): absolute kernels exp(-d2/2v) are ~e^-6000 even for two glimpses of
the same stimulus in 12288 dimensions (debug: every posterior exactly .5), so the concept x falls into at level s is
defined relatively, as Cobweb sorts an instance to its best child: n_eff_c = sigmoid(PMI_s) * sum_i counts_ic *
K_i / max_j K_j. Debug (rule1d, snapshot, canonical): Laplace-like curves (.67, .75, .8, .83, ... .94 for color; early
confusions for size); varied stays at .5 for novel photos (pixel prototypes do not generalise across scene nuisance).
sigma_p calibration (snapshot, 2 participants): 0.556 (median .98); the registered value is recomputed on the final
model by scripts/run_all.sbatch.

## T1 (2026-12-02, user request): taxonomy-track development model, feasibility run
Same recipe as R1 (EDM U-Net ch=96, 64x64, unconditional, batch 128, lr 2e-4, EMA 0.9995) on the ImageNet-1k
taxonomy subset (dpsych/taxonomy_feasibility.json: 52 classes, train split only, 66.8k images) with random horizontal
flips, 30k steps (~2 x 4 h, docs/PLAN_TAXONOMY.md feasibility budget). Output runs/taxo_dev. Go criteria as in
PLAN_TAXONOMY.md (superordinate >= .90, basic >= .75, subordinate above chance and below basic; peak noise level
ordered superordinate >= basic >= subordinate).

## R11 (2026-12-03): comparison learners get the same selection rule as the diffusion learner
Gap: the GCM / Prototype specificity (20) and CobwebPhoto alpha (0.01) had never been chosen by a stated rule
(only "draft" runs existed, before R8-R10). Principle: same budget and same selection rule for every learner.
GCM and Prototype specificity is chosen ONCE by scripts/calib_baselines.py on rule1d (never a reported design), by the
R8 rule: the broadest generalisation (smallest specificity on the grid 1-1000) at which one exposure to each of two
canonical stimuli that differ in one object factor gives >= .90 Luce-correct choices on the median object factor
(the same stimuli and participants as calib_sigma_p.py). Noise-free learners answer the same photograph
deterministically, so the criterion is the choice probability, not argmax over fresh glimpses. One value serves both
(with one exemplar per category, prototype = exemplar). CobwebPhoto: alpha 0.01 (the cobweb-psych continuous Smith &
Minda setting), fixed for every design; cobweb-psych retuned alpha per experiment (1e-6 to 0.6), and we do not.
Features: 16x16x3 area-averaged pixels, as in the drafts. If no specificity passes: stop and report.
Reported runs: scripts/run_baselines.sbatch (tag main, both conditions, same design order as run_all.sbatch).

### T1 outcome (2026-12-03): NO-GO for pixel-space prototypes
scripts/taxo_feasibility.py on runs/taxo_dev (30k steps), sigma_p 0.9 (the registered MPI3D value), 4 participants,
20 study / 50 test photographs per core class: superordinate .583 (chance .50), basic .350 (.25), subordinate .219
(.125); every noise level reads out about equally (no level structure). Go criteria: sup>=.90 FAIL, basic>=.75
FAIL, chance<sub<basic PASS, peak ordering FAIL. As on MPI3D-varied, pixel-space prototypes do not generalise
across natural photographic variation. Next step needs the user's decision (docs/ISSUES.md): kernels in the
denoiser's bottleneck features.

## R12 (2026-12-03, user approved "go for your recommendations"): bottleneck features + glimpse-spread bandwidth
Measured weakness (docs/ISSUES.md 2026-12-03 diagnosis): with v_s = per-pixel MMSE variance, a one-dimension
neighbour is down-weighted by 10^2-10^5 nats, so the R10 learner is a nearest-trace lookup (flat SHJ, base-rate and
unseen-prototype failures) and pixel prototypes fail T1. Principle (one, two parts that share it): a concept layer
compares instances in the developed model's own representation at that level, measured in units of perceptual noise.
(1) feature = the denoiser's bottleneck activation of x_s (net.mid output, 8x8x192), computed in the same forward
pass as the Tweedie mean; (2) bandwidth v_s = E||f(g1) - f(g2)||^2 / 2 for two independent glimpses of the same
development photo (dpsych/modes.glimpse_spread), so two looks at one stimulus are ~1 nat apart. No new free
parameter; everything else in R6-R10 (glimpses, PMI level weights, alpha = 1, relative best-child counts, Luce
choice) is unchanged. sigma_p is recalibrated under R12 by the R8 rule (results/calib_sigma_p_r12.json).
Ablation (registered now): pixel features + glimpse-spread bandwidth (isolates the bandwidth). The R10 runs
(tag main) are reported as the nearest-trace ablation.
Validation before any reported R12 run (non-reported tasks only): (a) identity: R10 defaults reproduce a
tag-main participant; (b) R8 calibration passes; (c) diag_structure: kernel gaps under R12 are reported (no
threshold; descriptive); (d) rule1d canonical + varied learning curves, 4 participants (calibration task);
(e) T1 on the taxonomy model with the R12 sigma_p. If (b) fails: stop and report. T1 decides only the taxonomy
track; it does not gate the MPI3D reported runs. Reported runs: tag r12, all designs, both conditions, human N.

### R12 validation outcome (2026-12-03): FAILS gate (d); no reported R12 runs
(a) identity: R10 defaults reproduce tag-main participant 0 of shj_type2, 384/384 identical choices.
(b) calibration passes: sigma_p 0.556 (median .92); ablation (pixel + spread) also 0.556 (median .98).
(c) kernel gaps under glimpse spread (results/diag_structure_r12.json): bottleneck H1 neighbour 0.40 nats at
sigma 0.9, <= 0.02 nats at sigma >= 3.8 (within-stimulus glimpse spread dwarfs between-stimulus differences);
pixel H1 24.6 (0.9), 9.7 (1.46), 4.6 (2.36), 1.6 (3.8), 0.17 (6.2), 0.03 (10): a graded hierarchy.
(d) rule1d, 4 participants per factor x condition: training accuracy .49-.56 everywhere (chance): FAIL.
(e) T1: sup .656, basic .515, sub .371 (pixel R10 .583/.350/.219); peak ordering passes (all peak at 0.9);
thresholds fail. Ablation T1: .651/.422/.268. Taxonomy track stays NO-GO.

## R14 (2026-12-03, user approved "your recommendations look good"): sensitivity sweep, not tuning
Question (user): is there a knob like Cobweb's alpha that controls the prototype-to-exemplar transition? The learner
has the same alpha (Laplace smoothing of label counts, R10, fixed 1). Sweep, reported as curves, never used to pick a
per-experiment value: alpha in {0.5, 1, 2, 4} x bandwidth in {mmse (R10, sigma_p 0.9), spread with pixel features
(R12 ablation, sigma_p 0.556 from results/calib_sigma_p_r12pix.json)}, canonical condition, human N, designs sm98,
ms78_exp1, ms78_exp2, hr77. Tag sweep_a{alpha}_{bw}. alpha = 1 / mmse is tag main (already run).

### R14 outcome (SM98, MS78 exp1 complete; exp2 / HR77 running)
alpha acts as a uniform learning-rate knob: SM98 early exception accuracy .78 / .75 / .73 / .64 (alpha .5 / 1 / 2 / 4,
mmse; spread .78 / .75 / .69 / .64), but early prototype accuracy falls in step (.83 -> .65); exceptions never go below
.5 early (the human signature). MS78 exp1 rho .86-.93 at every setting. Unlike Cobweb (larger alpha favours larger
categories), here alpha only smooths each trace's label counts toward uniform. Bandwidth matters little at fixed alpha.

## R14b (2026-12-03): sensitivity sweep of the perceptual noise sigma_p (the diffusion counterpart of "favour larger
## categories": coarser glimpses leave only coarse, prototype-like levels usable; repetition sharpens traces as
## sigma_p / sqrt(n), opening fine, exemplar-like levels)
sigma_p in {0.556, 0.9 (= main), 1.456, 2.357}, alpha 1, mmse bandwidth, canonical, human N; sm98 and ms78_exp1.
Reported as curves only; never used to pick a per-experiment value. Tag sweep_sp{sigma_p}.

### R14b outcome: sigma_p is not the knob either
SM98 early exception accuracy .81 / .75 / .76 / .64 for sigma_p .556 / .9 / 1.456 / 2.357 with early prototype accuracy
.81 / .78 / .78 / .69 (exceptions and prototypes fall together; never below .5 early); MS78 exp1 rho .90-.91 throughout.
Diagnosis (same as SHJ, ISSUES 2026-12-03): the relative best-child rule gives an item's own trace full weight, so an
exception is labelled correctly from its first exposure. Proposed R15 (awaiting user approval): concepts = mode basins
(dccg ascent, as in the taxonomy track); label counts pooled over stored traces whose modes share a basin at each level;
levels weighted by PMI as now.

## R15 (2026-12-03, user approved "Build and validate R15"): mode-basin concepts (dpsych/basins.py)
Measured weakness: R10 answers each item from its own trace (relative best-child rule), so SM98 exceptions are right
from the first exposure for every alpha and sigma_p (R14, R14b) and SHJ types tie. Principle: Cobweb sorts an instance
into a concept and predicts from the concept's pooled labels; the diffusion concept at level t is the instance's mode
basin. Mechanics: dccg ascent (zw_core, lr .3 (1 - ab), 150 iterations) from sqrt(ab) x + sqrt(1 - ab) eps (eps fixed per
stimulus) at t in {25, 50, 100, 150, 200, 300, 400, 500, 600, 800} (DDPM linear); one concept = modes within
2 sqrt(1 - ab) (taxonomy-track rule); p_t(c|x) = (n_c + 1) / (n + L); level weights = positive PMI vs 512 reference
development photos (R10). No glimpse noise (concepts are basins; the transition comes from counts accruing in fine basins).
No new free parameter. Validation before reported runs: rule1d canonical, 4 participants x 5 object factors; gate = mean
training accuracy above .6 on the median factor (chance .5); if it fails, stop and report. Reported runs (tag r15,
canonical): sm98, shj_type1-6, ms78_exp1, ms78_exp2, hr77, with R10 (tag main) as the ablation.
R15 validation (2026-12-03): rule1d canonical training accuracy .86-.99 for all 20 participants (5 factors x 4); gate
(> .6 median factor) PASSES. Reported runs (tag r15, canonical): the registered designs first, then every remaining
design (cheap: ~7 s per participant thanks to the mode cache), all reported.
R15 first result + diagnosis (2026-12-03): SM98 early exception accuracy .79 (fail; rise .79 -> .91). scripts/debug_r15.py
(one participant): every stimulus has its own basin at t <= 300 (14 singletons, no reference photo inside, PMI 3.7, 79%
of the weight); basins pool at t >= 400 (11 / 7 / 2 / 1) but carry ~21% of the weight. A first exposure creates a full-
strength fine concept, whereas Cobweb smooths a sparse node toward its parent. Proposed R15b (awaiting user): hierarchical
backoff p_t(c|x) = (n_c,t + alpha p_{t+1}(c|x)) / (n_t + alpha) (Cobweb-style alpha), alpha reported as a sweep.

## R15b (2026-12-03, user approved "Approve R15b + alpha sweep"): hierarchical backoff, Cobweb-style alpha
R15 with each level's prediction smoothed toward the next coarser level: p_t(c|x) = (n_c,t + alpha p_{t+1}(c|x)) /
(n_t + alpha), uniform at the root; a finer basin holding exactly the same pooled counts as the coarser one is the same
concept (no second update; Cobweb's path has one node per distinct concept). PMI level weights unchanged. alpha in
{0.5, 1, 2, 4}, all reported, never tuned per experiment. Gate per alpha: rule1d canonical (4 x 5 object factors)
training accuracy > .6 on the median factor. Reported runs (canonical): sm98, shj_type1-6, ms78_exp1, ms78_exp2, hr77;
tags r15b_a{alpha}.
R15b validation (2026-12-03): rule1d canonical training accuracy (mean of 4 participants) .92-.95 (alpha .5), .91-.95 (1),
.90-.93 (2), .88-.90 (4) on every object factor; gate passes at every alpha.
R15b SM98 result (2026-12-03, canonical, analyze.py; exceptions in segments 1-3 -> last 3 segments [95% CI of rise]):
alpha .5: .85 -> .95 (+.09 [.05,.13]); 1: .82 -> .94 (+.12 [.07,.16]); 2: .76 -> .92 (+.16 [.11,.20]); 4: .70 -> .91
(+.21 [.15,.26]). Prototypes/standards early .93 / .91 / .89 / .86. Larger alpha lowers early exception accuracy
monotonically and steepens the later rise (the Cobweb direction), but no alpha brings exceptions below .5 early: the
SM98 phase-change criterion fails at every registered alpha (R10 .75, R15 .79). Not extended beyond alpha 4 without
registration.

## R15c (2026-12-03, user approved "Yup, sounds good"): diffusion-native alpha = memory noise (dpsych/basins.py,
## NoisyTraceBasinLearner)
Cobweb's alpha does two jobs: granularity (diffusion: the noise level sigma_t) and evidence accumulation (a sparse node
defers to its parent until its own data dominate). The diffusion counterpart of the second: memory traces are noisy
(one exposure = glimpse x + sigma_m eps; n exposures -> noise sigma_m / sqrt(n)); a trace enters level t only when
sigma_t > sigma_m / sqrt(n) and falls there into the basin ascended (dccg) from its noisy observation; level t becomes the
trace's own after about n = (sigma_m / sigma_t)^2 exposures, a pseudo-count. Probe = clean photo (current perception is
precise, memory is not). Concepts pool counts of traces whose modes are within 2 sqrt(1 - ab) of the probe's mode;
alpha = 1 (Laplace) fixed; PMI weights (R10). Approximations: fixed encoding-error direction per participant x stimulus,
scaled 1 / sqrt(n); modes recomputed at n = 1, 2, 4, 8, ... sigma_m in {0.556, 0.9 (= registered sigma_p), 1.456}, all
reported. Gate per sigma_m: rule1d canonical training accuracy > .6 (median factor). Reported runs (after R15b's SM98
result, per the user's plan): sm98, shj_type1-6, ms78_exp1, ms78_exp2, hr77; tags r15c_sm{sigma_m}.
R15c validation (2026-12-03, job 4920805; rule1d canonical, mean of 4 participants per factor, median factor):
sigma_m 0.556: .633 (factors .554-.675) PASS; 0.9: .612 (.577-.654) PASS; 1.456: .600 (.577-.640) FAIL (not > .6; no
exception granted). Memory noise slows rule learning broadly (R15b .88-.95 on the same task). Reported runs submitted
for sigma_m 0.556 and 0.9 only.
R15c SM98 result (2026-12-03, canonical; segments 1-3 -> last 3 [95% CI of rise]): sigma_m 0.556: exceptions .57 -> .66
(+.09 [-.02,.20], CI includes 0), prototypes/standards early .60; sigma_m 0.9: exceptions .56 -> .70 (+.14 [.05,.24]),
prototypes/standards early .59. Exceptions never fall below .5 early; memory noise slows all items about equally
(prototype advantage early .03), so no phase change: the SM98 criterion fails at both sigma_m. Remaining designs still
run as registered (resume per subject on requeue).

## R16 (2026-12-03, user approved "Sure, go for it - the general goal is that we port all of the cobweb experiments using naturalistic stimuli in a 1:1 way"): Cobweb's prediction ported 1:1 onto the basin hierarchy (dpsych/basins.py, CobwebBasinLearner; run_experiment --learner basins --cobweb)
Diagnosis behind it: every earlier learner (R10, R15, R15b, R15c) averaged only the probe's own path with positive-PMI
level weights from basin-count ratios. Cobweb (Rational Account, 2603.29895; cobweb-psych main; cobweb-private
CobwebDiscreteTree::predict) instead expands up to max_nodes concepts best-first from the root, over the WHOLE tree, and
weights each by p(x|c) with count-smoothed likelihoods log p(x|c) = sum_attr log[(n_c(x_attr) + alpha) / (n_c + (V + 1)
alpha)]; label prediction (n_c(label) + alpha) / (n_c + V alpha). A rarely seen leaf is diffuse, so well-populated
look-alike concepts (the other category's prototype region) dominate early: the paper's SM98 phase change at alpha = 2.
Port: attributes = the basin a photo falls into at each noise level of T_GRID (V_t = basins seen at t); concepts =
distinct member sets of basins at all levels, parent = smallest strict superset, root = all studied items; probe
described by its own basins (unseen basin = unseen value). Recognition = sum_c w_c log p(x|c) over expanded nodes.
Settings copied from Cobweb, not tuned: max_nodes = 100; alpha per experiment as in the paper / cobweb-psych main
(SM98 2, HR77 1, MS78 0.1; others from docs/PORT_MAP.md). Reference check: Cobweb's own SM98 script rerun
(scripts/cobweb_sm98_check.sbatch). Gate per alpha in {0.1, 1, 2}: rule1d canonical training accuracy > .6 on the median
factor (4 participants). Reported runs after the gate: sm98 (alpha 2), hr77 (1), ms78_exp1/2 (0.1), then the rest of
the cobweb-psych set per PORT_MAP; tags r16_a{alpha}.
R16 reference (2026-12-03, job 4926000, scripts/cobweb_sm98_check.sbatch; cobweb-psych main exp_smith_minda.py run
unchanged in env "cobweb", alpha 2, max_nodes 100, 16 seeds; P(correct) by segment): exceptions .36 .34 .34 .42 .47
.51 .53 .55 .56 .57; prototypes .77 -> .98; standards .71 -> .96. Cobweb's current build reproduces the paper's phase
change (flat below .5 for 3 segments, rising from segment 4, crossing .5 at segment 6).
R16 validation (2026-12-03, job 4925600; rule1d canonical, mean of 4 participants per factor, median factor): alpha 0.1
.982, 1 .948, 2 .921; every factor within .005 of the median; gate passes at every alpha.
R16 SM98 result (2026-12-04, canonical, alpha 2): FAIL. Exceptions .72 early -> .94 late (+.22 [.17,.28]); prototypes/
standards early only .74, so no early prototype advantage. Diagnosis (scripts/debug_r16.py, job 4928082, participants
0-3 after segment 1): levels t = 25-300 are six IDENTICAL all-singleton partitions (every item its own basin), i.e. six
copies of one item-identity attribute (V = 14). Each copy multiplies the leaf's advantage over any multi-item concept
(alpha 2, n = 4: leaf (4+2)/(4+30) vs a 28-item concept (4+2)/(28+30) per copy, x1.7 each, ~x25 over six), so the
exception's own leaf (p(A) .75) wins at once; probe A7 P(A) .63. Cobweb's SM98 attributes are six independent binary
features with no identity attribute and no duplicated attribute. The coarse levels do carry the look-alike structure:
the exception sits with the other category's items at t = 500-600 in 3 of 4 participants, and items one feature apart
share more levels than items six apart (Hamming 1: 2.3-2.9 levels; 6: 1.0). Proposed R16b (awaiting user): one
attribute per DISTINCT partition (identical levels are one attribute, as identical member sets are one node).

## R16b (2026-12-04, user chose "Dedupe partitions (Recommended)"): one attribute per distinct partition
R16 with the attribute set rebuilt from the studied items whenever a new item arrives: levels whose basins partition the
studied items identically are ONE attribute (as identical member sets are one node), the probe read at the coarsest
level of each group (the broadest scale giving that partition); a one-block partition (all studied items in one basin)
is not an attribute (it describes no item; Cobweb's tasks have no constant feature; it would mechanically favour large
concepts) - this exclusion was fixed before any R16b result. Everything else as R16 (Cobweb predict, alpha per paper,
max_nodes 100). Gate per alpha in {0.1, 1, 2}: rule1d canonical > .6 median factor. Reported: sm98 (2) first, then
hr77 (1), ms78_exp1/2 (0.1); tags r16b_a{alpha}.
R16b validation (2026-12-04, job 4936987): median factor alpha 0.1 .842, 1 .793, 2 .756; passes at every alpha. Note:
accuracy is identical across all five factors (to 3 decimals), i.e. on rule1d the learner behaves as item memorisation
(no use of photo similarity); the gate tests learning, so it passes, but this is flagged.
R16b SM98 result (2026-12-04, alpha 2): FAIL. Choices: exceptions .61 early -> .86 (+.25 [.19,.32]); prototypes/
standards early .70. Posterior P(correct) by segment (scripts/sm98_curves.py): exceptions .49 .62 .71 .76 .79 .82 .83
.85 .86 .87, other items .60 -> .92; 3 of 16 participants below .5 for 1-2 segments, none with Cobweb's flat-then-rise
shape (Cobweb reference .36 .34 .34 .42 .47 .51 ...). Exceptions lag other items by ~.1 early and ~.05 late, no dip.
Hypothesis under test (scripts/diag_sm98_salience.py): the six physical factors are not equally salient to the model.
SM98 stimulus salience (2026-12-04, scripts/diag_sm98_salience.py, jobs 4937093/4937113, 16 participants, item pairs
differing in ONE abstract feature; noise levels of 10 at which the two photos share a basin / pixel RMS difference):
shape 3.41 / 10.3, size 3.22 / 10.3, vertical 3.12 / 18.4, horizontal 3.06 / 18.6, color 2.91 / 15.3, camera 1.03 / 33.8
(every camera pair: (0,2) 1.06, (0,1) 1.00, (1,2) 1.00). Five object factors are about equally salient to the model;
camera height is not (photos one camera step apart never share a basin below t = 800), so the SM98 port is not 1:1 with
the original's six equally salient letters: camera splits items by itself (A6 000001 and B6 111110 behave as extra
exceptions). The designs.py comment "provisional until the salience pilot says whether camera is admissible" is now
answered: inadmissible. Decision on the sixth feature pending (user).

## R17 (2026-12-04, user chose "Split position (Recommended)"): SM98 sixth feature from horizontal position
Stimulus change only (learner = R16b). SM_FACTORS = color, shape, size, hhalf, hoff, vertical (camera becomes a fixed
nuisance). hhalf in {0, 20} and hoff in {0, 10} combine into one horizontal band [h, h + 10), h = hhalf + hoff
(canonical photos at 5 / 15 / 25 / 35; bands disjoint for the varied condition). Calibration fixed before any SM98 run
with these stimuli (scripts/calib_hpos.py, job 4937186; levels of 10 shared by two canonical photos a horizontal
distance apart): delta 2 2.75, 4 2.56, 6 2.46, 8 2.54, 10 2.50, 12 2.46, 15 2.46, 20 2.54, 25 2.65 - flat in delta and
close to the object factors (2.9-3.4), unlike camera (1.0). Check after the change: scripts/diag_sm98_salience.py on the
new stimuli. Reported: sm98 canonical, alpha 2, tag r17_a2. Earlier sm98 tags used the camera stimuli (pre-R17 code).
R17 salience check (2026-12-04, job 4937315, new SM98 stimuli, 16 participants, one-feature pairs; levels shared / pixel
RMS): shape 3.31 / 11.3, size 3.31 / 11.4, vertical 3.06 / 19.2, hhalf 2.91 / 20.2, hoff 2.81 / 20.6, color 2.59 / 15.7.
All six features within 2.6-3.3 (camera was 1.0): the SM98 features are now comparably salient to the model.
R17 SM98 result (2026-12-04, job 4937316, alpha 2, R16b learner, split-position stimuli): FAIL. Choices: exceptions .65
early -> .89 (+.24 [.17,.32]); prototypes/standards early .69. Posterior by segment: exceptions .52 .65 .74 .79 .82 .85
.86 .88 .89 .89; other items .56 .71 .80 .84 .87 .89 .90 .91 .92 .93. Equal feature salience did not produce the dip:
exceptions lag the other items by only ~.05. Remaining structural difference from Cobweb: Cobweb's likelihood multiplies
six independent per-feature terms (the exception matches the other category on 5 of 6), whereas our attributes are
whole-photo partitions at each noise level, so family resemblance across features never accumulates.

## R18 (2026-12-04, user approved "Sure, let's go for it"): count-dependent continuous concepts (dpsych/gausscobweb.py)
Step 1 = mechanism check on Cobweb's own SM98 features and procedure (no diffusion; scripts/sim_r18*_sm98.py; P(correct)
of exceptions by segment; Cobweb discrete reference .36 .34 .34 .42 .47 .51 .53 .55 .56 .57, proto .77 -> .98, std
.71 -> .96). Hierarchy = mean-shift modes of the learner's exposure-weighted memory over a sigma grid (diffusion
marginals = Gaussian smoothings); read-out = Cobweb predict.
1a Gaussian concepts, v = s^2 + prior_var kappa / (n + kappa): FAIL (kappa 2: .66 .80 .86 ...; kappa 8: .54 .62 ...;
   proto = std). Unbounded densities: a leaf of exact copies is sharp after 4 exposures and wins at once.
1b per-dimension mixture p(x_d|c) = [sum_i w_i K(x_d - x_id) + kappa p0(x_d)] / (n + kappa) (continuous form of
   Cobweb's per-attribute smoothing; p0 = population kernel density): kappa 4 (= 2 alpha) .45 .54 .63 .70 ...; kappa 8
   .43 .44 .52 .58 ...; kappa 16 .43 .40 .42 .46 .50 .54 .58 ... (flat then rising) - but late proto < std (.86 vs .91).
1c Cobweb's EXACT discrete likelihood on our mean-shift hierarchy: .40 .49 .59 .66 ... (~ the mixture at kappa 4): the
   mixture likelihood is a faithful port; the remaining gap is the hierarchy.
1d hierarchy over [features, label] (Cobweb trains on the label as one more attribute): discrete .37 .47 .58 .65 ...,
   proto .77 > std .72 early (Cobweb .77 / .71); mixture kappa 4 .42 .53 .62 ...; kappa 8 .40 .42 .50 .57 .... Early
   values now match Cobweb; the flat stretch over segments 1-3 does not.
1e mass-weighted read-out n_c p(x|c) (+ label in concept formation): discrete .32 .33 .38 .42 .46 .49 .51 .53 .55 .56,
   proto .78 > std .73 early - Cobweb's curve. Cobweb's tree (scripts/cobweb_tree2_sm98.py): root -> two clusters
   {A7,B1-B6} / {B7,A1-A6} -> leaves, constant over learning; hundreds of single-exposure leaves in the look-alike cluster
   outvote the exception's one leaf early; n_c reproduces that vote.
Step 2a (CPU, scripts/sim_r18_photos.py): same learner on single-photo representations (bottleneck / pixel, PCA 6-64,
   study PCA): FAIL, exceptions .66-.70 early (no per-feature compounding in a non-additive space).
Step 2 pipeline (dpsych/gausslearner.py, run_experiment --learner gausscobweb --feat oracle|bottleneck|pixel; registered
   2026-12-04 before any reported run): attributes = physical factors (oracle; Cobweb's input, mechanism control) or PCA-16
   of the developed model's bottleneck / pixels; Cobweb's per-experiment alpha (sm98 2, hr77 1, ms78 .1, cf82 exp1/3 .5,
   exp4 .2, gb88 .5, hc84 .1; others 1); max_nodes 100; canonical. Smoke (sm98 oracle, 2 participants): exceptions .33 .31
   .36 .42 .46 .50 .52 .55 .56 .58 (Cobweb .36 .34 .34 .42 .47 .51 .53 .55 .56 .57). Tags r18_{oracle,bottleneck,pixel}.
R18 step 2 SM98 battery (2026-12-04, oracle features = physical factors, canonical, alpha 2, 16 participants;
posterior P(correct) of exceptions by segment, scripts/sm98_curves.py): main .35 .34 .39 .44 .47 .50 .52 .54 .56 .57
(Cobweb .36 .34 .34 .42 .47 .51 .53 .55 .56 .57); ablations: noprior .51 .62 .66 .68 ... .70 (never wrong: prior pull
necessary); nomass .37 .43 .56 .64 ... .81 (no flat stretch: mass weighting necessary); nolabel .36 .33 .37 .41 ... .54
(label helps, not essential). LS structure (sm98_ls): items A7/B7 .63 -> .88 = other items (no exception cost).
Shuffled labels (sm98_shuf, partial): .47 -> .71, others .51 -> .72 (slow, unstructured).
R16b hr77 (job 4937070) cancelled 2026-12-04 after 5h18m: superseded learner (R18).
R18 step 2 oracle, all designs (docs/RESULTS_r18_oracle.md, 2026-12-04): 49/62 signature checks. sm98 3/3; ms78 rho
.88 / .94 (3/4, 1/1); hr77 classification .78, recognition .92 (2/3; partial N); shj curves rho .83-.94, type order 3/3;
hv76 3/3 x 2; hc84 2-4/4; cf82 exp1/4 pass, exp3 conflict fail; gb88 0/2 (normative, no base-rate neglect); me88 2/3
(no inverse base-rate effect).
R18 step 2 bottleneck, all designs (docs/RESULTS_r18_bottleneck.md): 48/62 checks; ms78_exp1 0/4 (rho .80; near ceiling),
ms78_exp2 1/1, hr77 3/3 (classification .78, recognition .92), sm98 2/3 (exceptions .77 early), shj curves rho .84-.97,
type order 3/3, cf82 exp3 2/2, gb88 0/2, hv76 3/3 x 2, hc84 2-4/4, me88 2/3. SM98 controls (bottleneck): LS items A7/B7
.63 -> .95 = others; SHUFFLED labels .63 -> .95 = LS - the bottleneck learner memorises the 14 fixed photos, so category
structure gives no benefit (oracle: shuffled .47 -> .70 vs LS .63 -> .88).
Six-slot arrays (scripts/sim_r18_slots.py, 16 participants): varied photos (+-2 position jitter) degenerate (no learning,
.49 flat) in every representation; invariance analysis (scripts/invariance_slots.py, 8 participants): within / between
value distance .61-.93 in pixel, bottleneck s.2/1/2, Tweedie s.2/1/2, RCG MoCo-v3, SD-VAE (0 = invariant) - no tested
representation treats two photographs of the same slot value as the same. Canonical arrays (quantile grid, superseded):
pixel .40 .41 .41 .43 .44 .46 .46 .47 .47 .49 (proto .71 -> .80 > std .65 -> .77); untrained net similar.
Six-slot arrays, corrected scale grid (d1 = median nearest-distinct-neighbour distance; job 4938715, 16 participants;
exceptions by segment | proto vs std first -> last): canonical pixel .36 .40 .44 .45 .47 .51 .51 .52 .53 .55 | .77->.87
vs .72->.86; canonical bottleneck .40 .45 .50 .52 .55 .53 .59 .60 .61 .58 | .73->.88 vs .68->.86; canonical UNTRAINED
.39 .43 .48 .51 .54 .58 ... .63; varied (fresh photos) bottleneck .39 .38 .37 .36 .34 ... .35 | .73->.86 vs .66->.77,
pixel similar, UNTRAINED similar (prototype-dominated throughout, no transition: no exemplar is ever repeated); varied
"whole" (one attribute per array) .50 flat. Trained = untrained network in every condition: the slot-array effects come
from the slot structure + learner, not from the developed model's learned representation.

## R16c (2026-12-04, user: "Have we tried hierarchical extraction of the diffusion model and then operating over it in a
## cobweb-like way"): R16b (the developed model's own basin hierarchy, Cobweb predict) + mass-weighted read-out n_c p(x|c)
The one combination not yet tried: the extracted hierarchy with the read-out ingredient R18 showed necessary. SM98 (R17
stimuli), alpha 2, canonical, 16 participants; tag r16c_a2. Diagnostic of whether the frozen developed model's structure
can carry the effect; the model is not trained on the experiment here (see R19 plan).
R16c SM98 result (job 4940785, 16 participants, posterior): exceptions .50 .59 .66 .71 .74 .77 .79 .80 .81 .82, other items .54 -> .88: FAIL. Size weighting does not rescue the frozen developed model's hierarchy (its basins never place the exception with the other category's items: the model has not learned the lab categories).

## R19 (2026-12-04, user chose "Developed model (Recommended)"): the diffusion model is the participant (docs/PLAN_R19.md)
Step 0 = feasibility calibration of trial-by-trial learning (the 2026-12-02 token-learning failure used params=emb, SGD,
VARIED photos): rule1d_color, CANONICAL, 4 participants, existing DiffusionLearner (dpsych/learner.py; label tokens start
as copies of the null token; responses = ELBO), settings A all/adam_reset/lr 1e-4/k 8, B all/adam_reset/3e-4/8,
C all/sgd/1e-3/8, D emb/adam_reset/1e-2/8, E all/adam_reset/3e-4/4. Pass = training accuracy > .6 (same gate as the other
learners). Tags r19cal_{A..E}. If nothing passes: the label pathway must be made functional during development
(conditioning on single-factor tokens with null dropout) - to be registered separately.
R19 step 0 result (2026-12-04, rule1d_color canonical, 4 participants, training accuracy): A all/adam/1e-4/k8 .43-.66;
B all/adam/3e-4/k8 .47-.57; C all/sgd/1e-3/k8 .40-.59; E all/adam/3e-4/k4 .49-.63 (fine-tuning the whole network: chance);
D emb/adam_reset/1e-2/k8 .94-.99 PASS. Registered R19 setting = D: the developed network frozen (the prior), each category a
new label token (initialised as the null token) learned by Adam, 8 steps per trial; responses = the network's ELBO
(R2). Reported runs: sm98, sm98_ls, sm98_shuf canonical, 16 participants each; tags r19_D.
R19 SM98 result (setting D, 16 participants, posterior on training trials): exceptions .52 .69 .70 .69 .76 .72 .77 .73 .74 .72;
other items .74 .90 .89 .93 .93 .93 .93 .95 .95 .94. Checks: below .5 early FAIL (.62), rise later PASS (+.09 [.04,.15]),
prototypes/standards early PASS (.87). A lasting exception cost (prototype-dominated: one token per category on a frozen
network cannot memorise the look-alike item), no early dip (learning fast: any prototype phase ends inside segment 1),
noisy single-photo ELBO posteriors (participants swing .36-.99). Step-size sweep (the alpha analog; registered in
PLAN_R19 as reported, never selected): lr 3e-3 and 1e-3, k 8, sm98 canonical, tags r19_D_lr3e-3, r19_D_lr1e-3.
R19 SM98 controls (setting D, posterior; items A7/B7 | other items): LS .75 .79 .80 .85 .89 .86 .86 .86 .86 .94 | .70 -> .92
(no cost: the exception cost is structural, as in the original); shuffled labels (14/16 participants) .69 -> .88 | .64 .81
.85 ... .88 (slower than real categories early: family resemblance helps the network; arbitrary labels still learnable).
R19 step-size sweep (sm98, posterior; exceptions | others): lr 1e-2 .52 .69 .70 ... .72 | .74 -> .94; lr 3e-3 .55 .67 .68
.72 .79 ... .75 | .70 -> .96; lr 1e-3 (14/16) .45 .61 .64 .70 .76 ... .77 | .66 -> .97. Slower learning deepens the early
exception error (monotone), no multi-segment flat stretch yet; lasting exception gap as in Cobweb's own run (.57 vs .96).
Sweep extended one step (registered before results): lr 3e-4, tag r19_D_lr3e-4. All sweep values reported.

## R19b (2026-12-04): glimpse encoding in the network learner (R8's imperfect perception)
Measured weakness (scripts/r19_structure_table.py, 4 participants x lr 1e-2 / 1e-3): the network HAS the dichotomy -
high-noise (sigma > 1) class evidence is negative for the exceptions at every segment (prototype route, the other
category) and positive for prototypes/standards; low-noise (sigma < .1) evidence is positive and grows (exemplar route) -
but the low-noise evidence is tens of nats from the first segments (the frozen network already represents the fixed
photograph exactly; the token only points at it), so it decides every response. Principle (R8, registered 2026-12-02):
perception is noisy; one study exposure = the photograph observed at perceptual noise sigma_p (fresh per trial), so a
category token can acquire fine detail only as glimpses accumulate (noise of the mean ~ sigma_p / sqrt(n): the network
counterpart of Cobweb's count-dependent alpha). Probe = the clean photograph. sigma_p = 0.9 (registered MPI3D value),
0.5 and 0.2 reported as a sweep. Setting D otherwise (emb, adam_reset, lr 1e-2, k 8). Gate per sigma_p: rule1d_color
canonical training accuracy > .6 (4 participants). Reported: sm98 canonical 16 participants; tags r19b_g{sigma_p}.
R19b gate sigma_p 0.9 (job 4942070): rule1d_color training accuracy .517 .508 .492 .642 (mean .54) FAIL (< .6); sm98 runs at 0.9 cancelled (not reportable; no exception).
R19b gate sigma_p 0.5 (job 4942073): .600 .508 .550 .625 (mean .57) FAIL; sm98 runs at 0.5 cancelled.
R19b gate sigma_p 0.2 (job 4942076): .642 .542 .483 .517 (mean .55) FAIL; sm98 runs at 0.2 cancelled. R19b closed: glimpse
noise at study breaks token learning at every sigma_p (setting D without glimpses: .94-.99). Reading: the network's class
evidence lives almost entirely at low noise (R19 structure table: high-noise evidence 1-3 nats vs low-noise tens of nats);
a token trained on noisy glimpses cannot learn the low-noise detail of the clean probe, and the high-noise route alone is
too weak to classify.
R19 band classifiers (scripts/r19_band_classifiers.py, structure read-out, 4 participants; P(correct) from ONE noise band):
lr 1e-2 high sigma > 1: exceptions .12 .38 .25 .38 .50 .38 ... .38, prototypes 1.00, standards .90-.97 (PROTOTYPE classifier);
low sigma < .1: exceptions .88 .88 .88 .88 .88 .75 .62 .75 .88 .88, prototypes 1.00, standards .90-.97 (EXEMPLAR classifier);
lr 1e-3 the same (high: exceptions .38-.50; low: .50 -> .88). The trained network contains both models, by noise level
(Cobweb tree depth <-> noise level). The full-ELBO response is dominated by the low-noise (exemplar) band from the start,
hence no early prototype phase in the combined response.

## R19c (2026-12-04, user chose "Reliability-weighted read-out (Recommended)"): band votes weighted by running reliability
The network (setting D: frozen developed model, learned category tokens, Adam lr 1e-2, k 8) with R19b glimpse encoding at
study (sigma_p, fresh per trial; probe clean). Read-out (scripts/run_experiment.py ReliabilityAdapter, --readout
reliability): three noise bands (low .01-.1, mid .1-1, high 1-20; from the R19 structure analysis) each vote with their own
class answer (band-restricted ELBO, shared noise); the votes are combined by the Bayes-optimal rule for independent
classifiers of known accuracy, weight_b = log r_b / (1 - r_b), r_b = (correct_b + 1) / (n_b + 2) = the band's running
accuracy on the participant's own training trials. Prediction: glimpse noise leaves the high band learnable and makes the
low band unreliable until glimpses accumulate, so responses follow the prototype route early and the exemplar route
later. sigma_p = 0.9 (registered R8 value) primary; 0.5, 0.2 sweep; 0 = no-glimpse ablation. Gate per sigma_p: rule1d_color
canonical training accuracy > .6 (4 participants). Reported: sm98 canonical (16); then sm98_ls, sm98_shuf at the primary.
Tags r19c_g{sigma_p}.
R19c gate sigma_p 0.9 (job 4942604): .608 .567 .383 .533 (mean .52) FAIL; sm98 at 0.9 cancelled.
R19c gates sigma_p 0.5: .608 .583 .400 .533 (.53) FAIL; 0.2: .650 .550 .400 .542 (.54) FAIL; sm98 at 0.5/0.2 cancelled. Near-identical across sigma_p -> suspect the read-out (zero weights at start, discrete votes), checked by the sigma_p 0 ablation.
R19c gate sigma_p 0 (no glimpses, reliability read-out; job 4942613): .975 .967 .917 .917 PASS -> the read-out works; glimpse noise itself prevents token learning (even at .2). sm98 at sigma_p 0 running.
R19 lr 3e-4 (16 participants): exceptions .44 .56 .57 .63 .64 .65 .69 .69 .70 .71 | others .61 -> .94. Full sweep monotone:
slower learning = lower early exceptions and slower recovery, but at no rate a multi-segment stretch below .5.
R19c sigma_p 0 (reliability read-out, no glimpses; 12/16 participants): exceptions .49 .58 .57 .64 .65 .65 .70 .68 .69 .70 |
others .59 -> .88: no prototype phase either (the low-noise band is accurate from the first blocks, so it earns trust first).
R19c sigma_p 0 final (16 participants): exceptions .50 .58 .57 .65 .65 .64 .69 .67 .67 .66 | others .59 -> .88.

## R19 all designs (2026-12-04, user "Go for it" on: write up the network's SM98 results, run the same network protocol on
## every other effect, per-band tokens as a registered follow-up)
Setting D unchanged (frozen developed network, learned category tokens, Adam lr 1e-2, k 8, ELBO read-out R2), canonical,
human N, every design: ms78_exp1/2, hr77, shj_type1-6, cf82 (all), gb88, hv76 (both), hc84 (all 8), me88. Tag r19_D.

## R19d (2026-12-04, user "Go for it"): per-band category tokens, slower fine-detail learning (dpsych/learner.py BandTokenModel)
Measured weakness: the network's exemplar route (sigma < 1: low + mid bands classify exceptions correctly, R19 band
classifiers) is learned as fast as its prototype route (sigma > 1), so it decides responses from the first blocks.
Principle (Cobweb's count-dependent alpha, network form): coarse structure is acquired faster than item detail. Each
category has a COARSE token (used where sigma >= 1) and a FINE token (sigma < 1; the band boundary from the R19 analysis,
fixed before any R19d run); both start as the null token; the fine token moves fine_ratio of each Adam step. Read-out =
ELBO (R2). Setting D otherwise. fine_ratio in {1 (= R19, control), 0.3, 0.1, 0.03}, all reported (the alpha analog).
Gate per ratio: rule1d_color canonical > .6 (4 participants). Reported: sm98 canonical (16); then LS/shuffled at the ratios
that show a phase change. Tags r19d_f{ratio}.
R19d gates: fine_ratio 0.3 .992 .983 .967 .975 PASS; 0.1 .983 .975 .933 .975 PASS (0.03, 1 pending).
R19d gate fine_ratio 0.03: .958 .983 .925 .975 PASS.
R19d SM98 interim (2026-12-05 01:10; 10-12/16 participants per ratio; exceptions | others): f1 .54 .84 .74 .74 .77 .81 .82
.80 .87 .81 | .77 -> .96; f.3 .55 .72 .73 .75 .81 .79 .82 .80 .79 .82 | .74 -> .98; f.1 .46 .64 .68 .69 .74 .79 .80 .78 .81
.81 | .70 -> .98; f.03 .46 .54 .57 .60 .57 .65 .71 .72 .74 .74 | .66 -> .97. Monotone: slower fine tokens delay the
exceptions' recovery (near chance for 5 segments at .03 while others reach .94), not yet below .5 after segment 1.
Sweep extended one step (registered before its results, 2026-12-05 01:10): fine_ratio 0.01 (gate + sm98), tag r19d_f0.01.
R19 all designs, first results (docs/RESULTS_r19_D_subset.md, 2026-12-05 01:30): ms78_exp1 rho .98 with human item ordering
(2/4 checks: prototypes not the top two), ms78_exp2 rho .92 (1/1); hr77 classification rho .90, recognition rho .80 (1/3:
prototype not best, frequency raises classification too); cf82 exp1 pass (consistent .81 vs .62 uncorrelated), exp3
conflict fail (.49). The network itself (frozen developed model + learned tokens) - no hand-written learner.
R19d gate fine_ratio 0.01 (job 4943477): .942 .967 .875 .933 PASS.
R19d SM98 final curves (posterior; exceptions | others; 16 participants except f.01 12/16 at 02:10): f1 .52 .75 .73 .75 .73
.74 .79 .77 .79 .77 | .76 -> .96; f.3 .53 .70 .70 .74 .78 .76 .82 .80 .81 .81 | .73 -> .98; f.1 .45 .61 .67 .69 .73 .73
.78 .77 .79 .80 | .70 -> .98; f.03 .45 .54 .58 .62 .60 .62 .70 .69 .73 .72 | .66 -> .97; f.01 .45 .49 .51 .49 .47 .51 .57
.60 .60 .59 | .63 .77 .84 .87 .89 .91 .92 .92 .93 .94. At f .01 the exceptions show NO gain for six segments while the
other items climb .63 -> .91, then rise from segment 7 - Smith & Minda's verbatim description ("profound improvement on the
prototypes without any improvement on the exception items" for > 200 trials) - at chance rather than below it (Cobweb .34).
Monotone over the sweep (exception gain segments 1-4: f1 +.23, .3 +.21, .1 +.24, .03 +.17, .01 +.04). Per the registration
(controls at the ratio that shows the transition): sm98_ls and sm98_shuf at f .01; structure read-out at f .01.
R19 network, all finished designs (2026-12-05 02:40, docs/RESULTS_r19_D_subset.md): 35/44 checks. ms78 rho .98/.92; hr77
classification .90 recognition .80 (1/3); shj curves rho .72-.92, order I < III-V < VI pass, II < III-V fail (II 10.8 vs
9.2); cf82 exp1/4 pass, exp3 conflict fail; GB88 PASS 2/2 (P(rare|S1..S4) .85 .63 .51 .31; closer to human base-rate
neglect than to normative, |.07| vs |.30|) - the oracle learner failed it; ME88 inverse base-rate effect PASS (P(R|PC+PR)
.84) - oracle failed; shared-cue check fails (.75); hc84 finished cells 3-4/4. Pending: hv76, hc84 feedback high/mixed,
nofeedback mixed.
R19d fine_ratio .01 SM98 final (16 participants): exceptions .45 .50 .52 .52 .50 .51 .57 .59 .62 .58 | others .63 .77 .83
.87 .88 .90 .91 .92 .93 .93. Flat at chance for six segments while the other items are learned, then rising. Individual
participants vary: s04 .44 .48 .39 .31 .25 .35 .33 .45 .55 .62 (Cobweb's full shape: below .5, then recovery), s11 .26 .22
.20 .22 .24 .37 .31 .45 .54 .39, s13 .26-.48; others above .5 throughout (s09, s10, s14). Controls (partial, 02:59): LS
(9/16) A7/B7 .63 -> .88 = others .59 -> .91 (no exception cost); shuffled (7/16) .53 -> .80, others .59 -> .87 (slower than
real categories).
Figure figures/sm98_network.png (scripts/plot_sm98_network.py): (a) Cobweb; (b) network R19 (one token): exceptions correct
from segment 2; (c) network R19d f .01: B exception P(A) .59 .54 .53 .55 .53 .53 (misclassified six segments) -> .43 .43 .42
.40 (crosses at segment 7), A exception near chance then rising; prototypes > standards throughout; (d) inside the network:
high-noise band misclassifies exceptions every segment, low-noise band classifies them correctly.
R19d f .01 controls final (16 each): LS A7/B7 .60 .75 .79 .83 .85 .85 .90 .89 .87 .91 = others .60 -> .90 (no exception
cost: the flat phase is structural); shuffled labels .50 -> .84, others .56 .66 .71 ... .86 (slower than real categories,
SM98 others .63 -> .93). Band classifiers at f .01 (4 participants) are noisier than at setting D and do not separate the
routes as cleanly. 
Overnight (2026-12-05 04:00), pending the author's decision on one uniform learner for the paper: every other design rerun
with per-band tokens at fine_ratio .01 (tag r19d_f0.01). Not reported unless the author chooses it.
R19 setting D complete except hv76_mixed (docs/RESULTS_r19_D.md, 05:40): 46/59 checks; hc84 feedback high 2/4 (no
learning at high distortion), mixed 3/4, all no-feedback 4/4; hv76_uniform_low 2/3 (category-size effect reversed).
R19d f .01 all-design rerun (pending the author's decision; partial, docs/RESULTS_r19d_f0.01_subset.md): sm98 3/3
(exceptions .48 early, +.12 [.06,.18] later, prototypes/standards .75 early); hr77 3/3 - the never-seen prototype is
classified best (.68 vs .57-.62) and frequency raises recognition (+2.72) but not classification (+.03 [-.05,.12]), the
human pattern (+2.50 / +.07), both FAILED with one token per category (setting D 1/3); ms78_exp1 rho .94 (2/4); cf82 exp1
pass. Remaining designs running.
R19d f .01 more designs (06:25): ms78_exp2 0/1 (P(A)7 .84 < item 4 .97; setting D PASS .94 > .88); cf82_exp3 1/2 =
setting D exactly - by construction: familiarity is read from the lab-context token, which per-band tokens leave untouched
(fine_ratio scales rows 18+ only; Adam is per-row; backbone frozen), so recognition-only designs (cf82 exp1/3) cannot
separate the two settings; gb88 1/2 - order S1 > S2 > S3 > S4 holds (.29 .13 .09 .01) but the curve sits near the
normative one (|.14| vs neglect |.37|), whereas setting D shows base-rate neglect (PASS 2/2). Trade-off so far: per-band
tokens gain SM98 transition and HR77 prototype/frequency, lose MS78 exp2 and GB88 neglect. Remaining: shj, cf82_exp4, me88,
hv76, hc84.
R19d f .01 vs setting D on the 17 designs both have finished (09:30, docs/RESULTS_r19d_f0.01_subset.md vs
RESULTS_r19_D_subset.md; hc84 and hv76_mixed still running at f .01): 20/27 vs 18/27. f .01 gains: sm98 transition (3/3 vs
2/3), hr77 prototype + frequency dissociation (3/3 vs 1/3), hv76 category-size effect (sizes 3/6/9 .57 .66 .69; D .65 .58
.50), ME88 base rate on the shared cue (P(R|I) .31; D .75), SHJ learning curves closer to human (rho .82-.98 vs .72-.92;
slower, errors I 13.9 ... VI 27.4 vs 6.7 ... 11.6). f .01 losses: ME88 inverse base-rate effect (P(R|PC+PR) .41 vs D .84),
GB88 base-rate neglect (near normative), ms78_exp2. Unchanged: SHJ II < III-V fails in both; ms78_exp1 2/4; cf82 identical.
Reading: the coarse (high-noise) tokens track category frequency, so with the fine route slowed the network respects base
rates (GB88 normative, ME88 shared cue, HV76 size); with one token per category (D) the network neglects base rates and
shows the inverse base-rate effect. Neither setting passes everything; the choice of one learner is the author's.
2026-12-05 12:00 all designs finished for both network learners (before the bug below): f .01 55/62, setting D 49/62.
hv76_mixed 3/3 both (f .01 sizes 3/6/9 .40 .60 .81; D .43 .49 .61); hc84 feedback f .01 4/4 in every cell (high: size
.11 .41 .63), D low 3/4 (size effect reversed), medium 4/4, high 2/4 (no learning at high distortion), mixed 3/4.
BUG (confirmed 12:15) - HC84 no-feedback cells, diffusion learner, both settings: DiffusionLearner.study(photo, None)
trained only the lab-context token, so the category tokens never moved; every test posterior was exactly uniform (1/3)
and all four distortion cells gave identical numbers (P .44, H .38, acc .417) in both settings. Their 16 "passes" per
setting came from chance plus post-hoc label matching, which lifts chance (.33) to ~.42. The weakness in the check:
"above chance after label matching" uses .333 as chance; it should use the label-matched chance level.
Fix (scripts/run_experiment.py Adapter.study): with no feedback the network labels the photo by sampling its own
posterior (training grid) and trains that token - the rule procedures.py documents and GaussCobwebLearner already uses.
Tokens start identical, so early labels are random and categories form as the tokens diverge. Check on participant 0
(f .01, low): posterior after the fix .04 .02 .94 vs exactly uniform before. Old results kept as
results/hc84_nofeedback_*/diffusion_canonical_<tag>_nofbbug; all 4 cells x 2 settings rerun (jobs r19nf_*).
Corrected totals until the rerun lands, i.e. without the no-feedback cells: f .01 39/46, setting D 33/46.
Analysis fix (12:20): the no-feedback "learning above chance" check now compares with the label-matched chance level
(permutation null: each participant's choices shuffled over items, Hungarian match, 200 draws; scripts/analyze.py
matched_chance). On the bugged results it gives .417 vs chance .418 -> FAIL, as it should (docs/RESULTS_r19_D_nofbbug_subset.md).
The other no-feedback checks (P > H, L > H, size) also passed on chance responses after matching (.44 vs .38); they are read
only together with the chance check.


---
## Round-5 Pre-Registration (2026-12-09, committed BEFORE launching final v4 / 60000+ runs)

- **Code locked:** `dpsych/cond_rdm_learner.py` (`ConditionalRDMLearner`, Shared-Backbone Prior-Factored Class-Conditional RDM), `scripts/run_r5_final_suite.py`.
- **Single frozen configuration across ALL 8 Track 2 paradigms (selected strictly on pilot pools `rcg_track2_pools.npz` and legacy `rcg_celeba6_128_z.npz` with pilot seeds 9000+; ZERO `v4` or ID-disjoint CelebA peeking):**
  - `rank=8`, `use_t_mod=True`, `lr=2.0e-4`, `cond_lr_mult=2.0`, `k_steps=1`, `n_noise=16`, `prior_wd=1e-4`, `beta_post=0.2`, `score_scale=2.0`, `prior_factor_train=True`, `loss_weight="inv_var"`, `n_eps=4`, `eval_fp32=True`.
- **Primary architectures compared head-to-head on identical seeds:**
  1. `tabula_cond_rdm`: Tabula-Rasa `ConditionalRDMLearner` (randomly initialized backbone via `make_truly_untrained`, zero ImageNet pretraining advantage, zero external classifier head, zero stored exemplars).
  2. `pre_cond_rdm`: Pretrained ImageNet-prior $\theta_0$ `ConditionalRDMLearner` (exact same frozen config, testing developmental-prior transfer vs. proactive interference).
  3. Matched baselines (`baselines_v5`): `Cobweb`, `GCM (c=16)` + `FixedEmptyGCM`, `GCM c-sweep {0.5,1,2,4,8,16}`, `Prototype (c=16)`, `MLP (1e-3)`, `Slow-MLP (1e-4)`, `Rising-c GCM`, exact RCG-schedule `Multi-t KDE` (`betas = linspace(sqrt(0.0015), sqrt(0.0195), 1000)^2`), `Multi-c GCM`.
- **Pre-registered held-out data, sample sizes, and fresh seed ranges (homogeneous L40S GPUs):**
  - ImageNet-val cache: `results/rcg_track2_valonly_disjoint_v4.npz` (0/480 pilot overlap in study & test; 15 tr / 15 va per class).
  - CelebA-6 cache: `results/rcg_celeba6_id_disjoint_z.npz` (0/720 celebrity-ID overlap).
  - SM98 all 3 pre-test-passing pairs: `car_boat` (`60000+`, N=24; LS `60300+` N=16; Shuf `60400+` N=16; modes `N=12`), `car_dog` (`61000+`, N=24; modes `N=12`), `boat_dog` (`61500+`, N=24); full `fp32/n_eps=32` per-$t$ across all N=24.
  - HR77 (`62000+`, N=24): studied-centroid + independent class-mean prototypes, hard accuracy, scale-free recognition AUROC, coarse (500..700) vs fine (100..300) fuzzy-trace AUROC, GCM $c$-sweep.
  - HV76 (`63000+`, N=24): Standard 3/6/9 size transfer, Low vs High distortion, response-rate balance.
  - HC84 (`64000+`, N=24): Feedback vs soft-EM No-Feedback, Hungarian permutation accuracy vs 50k-rep null (.427), degeneracy count, % > p95 (.50), measured logit std.
  - GB88 (`65000+`, N=24): exact marginal $P(\text{Rare} \mid S_i=1)$ and single-symptom `(1,0,0,0)` for likelihood-only (`no_prior`) and full Bayes (`with_prior`) + ablations (`unfactored_ce`, `gen_only_b0`).
  - MS78 Exp 1 (`66000+`, N=24) & Exp 2 Balanced 5:5 (`66500+`, N=24) & Original 5:4 (`66200+`, N=24).
  - CF82 Exp 1 correlated/uncorrelated (`67000+`/`67100+`, N=24) & Exp 4 (`67500+`, N=24).
  - SHJ Varied Faces & Canonical-8 (`68000+`, N=16, Types I, II, IV, VI).
- **Track 1 controls already completed:** `scripts/pilot_r5_track1.py` -> `results/pilot_r5_track1.json` (50,000 stratified ImageNet-1k train-fit KMeans/Ward/KDE controls + unified-readout Tanaka 2005 Basic-vs-Subordinate expertise + held-out breed transfer + labeled non-diffusion baselines).

---

## Round-6 Frozen Configuration & Directional Hypotheses (Leak-Free v5 Split, Seeds 70000+)

- **Split Hygiene:** Track 2A uses `results/rcg_track2_valonly_disjoint_v5.npz` (exact 20/20 pilot photo exclusion on all 26 piloted classes; `max_matched_l2 = 0.059`, `min_v5_tr_l2 = 1.086`, `min_v5_va_l2 = 0.925`, `0/480` pilot overlap). Physical Gaussian pixel-blur probes use `results/rcg_v5_blur_z.npz` ($\sigma \in \{0, 2, 4, 8, 16\}$ px; `mean_l2(s0 vs v5_va) = 7.9e-6`). Track 2B uses `results/rcg_celeba6_id_disjoint_z.npz` (`0` shared celebrity IDs between train and test).
- **Frozen Diffusion Configuration (`BASE_COMMON`):** `rank=8`, `use_t_mod=True`, `lr=3e-4`, `cond_lr_mult=3.0`, `k_steps=1`, `n_noise=16`, `prior_wd=1e-4`, `loss_weight="inv_var"`, `score_reduction="mean"`, `score_scale=256.0` (exact Gaussian ELBO scale), `eval_fp32=True`, `n_eps=4` (`32` for per-$t$ audits). Every simulated learner in random-backbone arms receives its own independent random backbone seed.
- **Arms Evaluated:**
  - Clean 2×2 Pure-Generative Factorial (`alpha_diff=1.0`, `beta_post=0.0`, zero cross-entropy): `sep_rand_gen`, `shared_rand_gen`, `shared_pre_gen`, `sep_pre_gen`.
  - 1:1 Mean-Scaled Objective Ablations (`post_temp=1/16`): `shared_rand_hyb` (`alpha_diff=1.0, beta_post=0.5`), `shared_rand_ce` (`alpha_diff=0.0, beta_post=1.0`).
  - Matched Non-Diffusion Baselines on identical splits & seeds `70000–78999`: `Cobweb`, `GCM` ($c=16$ + 6-pt $c$-sweep), `Rising-c GCM`, `Prototype`, `ALCOVE`, `SUSTAIN`, `OnlineGaussian`, `MLP (1e-3)`, `Slow-MLP (1e-4)`, `Multi-t KDE`, `3-Means (20 & 1 starts)`, `OnlineSoftProto`.
- **Directional Hypotheses Locked Prior to `v5` Launch:**
  - **H1 (Pure-Generative Diffusion & Denoising Isolation):** `sep_rand_gen` ($\beta=0$) learns SM98 studied & unseen exceptions with a coarse-to-fine scale transition ($t=100$ exc > $t=800$ exc while preserving $t=100$ typicals), beats trivial class-mean denoising MSE across $t \le 600$ and linear shrinkage across $t \ge 400$, whereas `shared_rand_ce` ($\alpha_{\text{diff}}=0$) degrades denoising MSE above random noise and disrupts the coarse-to-fine / HV76 structure.
  - **H2 (Clean 2×2 Interaction):** On exact stratified 3:1 GB88, `sep_pre_gen` produces anti-neglect ($S_1 \ll .50$), whereas `shared_pre_gen` mitigates anti-neglect and `sep_rand_gen` produces an uncompressed likelihood ($S_1 > S_4$) and near-normative `+Prior` posterior.
  - **H3 (Unsupervised Soft-EM HC84):** `sep_rand_gen` (`beta=0`) achieves substantially above-null No-Feedback accuracy with `0/24` degenerate runs on exact 3-epoch matched splits, compared directly against `3-Means`, `OnlineSoftProto`, `SUSTAIN`, and `OnlineGaussian`.
  - **H4 (Physical Pixel Blur):** Blurring held-out SM98 photos ($\sigma = 0 \to 16$ px) degrades exception accuracy more sharply than typical accuracy across scale-space learners.
  - **H5 (Integral-Face Limits):** Testing whether learned dimensional attention (`ALCOVE`, `SUSTAIN`) unlocks MS78 `7 > 4`, CF82 correlations, or SHJ Type II on MoCo-v3 face embeddings.


## R7 — I-MMSE Attentional Pure-Generative Diffusion, 12-Paradigm Classic Canon, 3DShapes Separable Bridge, and Confirmatory Naturalistic `v5` Extensions (Frozen 2026-12-10 before any `v5` confirmatory run)

- **Mechanism (100% pure generative, $\beta = 0$, zero cross-entropy):** Per-dimension Tweedie denoising gain between unconditional null and class-conditional denoisers $\Delta_j = e_{\varnothing,j} - e_{c,j}$ (Guo, Shamai, & Verdú, 2005 I-MMSE) tracked via EMA on labeled trials only (unlabeled soft-EM stays cleanly isotropic $w_j = 1$ since $I(Z_j; C)$ requires labels). Denoising loss remains unweighted across all dimensions; normalized attention weights $w_j = D \cdot \mathrm{softmax}(\eta\,\mathrm{ReLU}(\widehat{I}_j) / \max(\mathrm{mean}(\mathrm{ReLU}(\widehat{I})), \epsilon))_j$ weight only the generative classification score $s_\theta^{(w)}(z, c)$.
- **Frozen hyperparameters (selected strictly on classic pilot `pilot_immse_r7` and disjoint ImageNet dev pool `pilot_immse_imagenet_dev`, zero touch of `v5`):**
  - Classic 12-paradigm suite (`PureGenDiffusionLearner`, $D \in [3, 20]$): `width=128, depth=3, rank=8, lr=3e-3, k_steps=2, alpha_diff=1.0, beta_post=0.0, immse_eta=2.0, immse_ema=0.08, immse_floor=0.05, immse_train_weight=False`.
  - 3DShapes separable-visual bridge (`ConditionalRDMLearner`, $D = 256$ frozen MoCo-v3): `immse_eta=2.0, immse_ema=0.05, immse_floor=0.02`.
  - Naturalistic ImageNet `v5` + CelebA ID-disjoint (`ConditionalRDMLearner`, $D = 256$): `immse_eta=1.5, immse_ema=0.04, immse_floor=0.02, alpha_null=0.5`, all other hyperparameters identical to frozen Round-6 `Pure-Gen (Sep, Scratch)` (`lr=3e-4, cond_lr_mult=3.0, k_steps=1, n_noise=16, prior_wd=1e-4, beta_post=0.0`).
- **Pre-specified confirmatory hypotheses:**
  - **H7.1 (SHJ Human Ordering):** Pure-Gen I-MMSE ($\beta=0$) achieves `Type I > Type II > {III, IV, V} > Type VI` ($\rho > 0.90$ vs. Smith, Minda, & Washburn 2004 human accuracies), causally reversing isotropic DDPM's `IV > II`.
  - **H7.2 (12-Paradigm Unified Breadth):** Across all 12 classic `cobweb-psych` + ME88 + PK70 paradigms, Pure-Gen I-MMSE achieves the highest overall human-signature coverage across all 10 model families, including monotonic Fan Effect, unsupervised Murphy-Smith basic-level hierarchy, CF82 correlation sensitivity, HR77 recognition fit, and HC84 unsupervised accuracy.
  - **H7.3 (3DShapes Separable-Visual Bridge):** Moving from entangled CelebA faces to visually separable 3DShapes images under the *identical* frozen MoCo-v3 encoder unlocks above-chance held-out SHJ Type II, positive MS78 `7 > 4`, and SM98 exception mastery.
  - **H7.4 (Naturalistic `v5` I-MMSE & Extended Paradigms):** Frozen I-MMSE ($\eta=1.5$) improves unseen exception accuracy on leak-free `v5` SM98 (exact matched Round-6 seeds `70000+` for paired $t$-tests vs. Round-6 isotropic Pure-Gen & GCM/ALCOVE), while trace diffusion ($t = 100 \to 800$) produces prototype resistance to forgetting on calibrated Posner & Keele (1970) and naturalistic `v5` photos.
