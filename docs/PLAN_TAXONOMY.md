# Track 2: everyday objects in real-world taxonomies

Status 2026-12-02, draft. Track 2 uses everyday-object photographs organised by published taxonomies. It tests
effects that only natural categories have. No new human data: comparisons use published rankings and effect
directions. "(verify)" marks a claim about a paper's content still to be checked against the PDF.

**Decisions.**
- Taxonomies: Rosch et al. 1976, Rosch & Mervis 1975, Jolicoeur et al. 1984, Tanaka & Taylor 1991.
- Images: ImageNet-1k (local, /coc/dataset/ImageNet/ILSVRC2012) at 64x64; THINGS only as a secondary
  typicality set.
- Learner: our own **unconditional** EDM U-Net (R1 recipe), trained from scratch on an unlabeled,
  taxonomy-balanced ImageNet-64 subset.
- Designs: basic level, typicality, entry level, expertise and Macé are natural here. Base rate and label
  feedback are semi-natural. SHJ, SM98, correlated features and probability matching are MPI3D only.

## 1. Taxonomies

**Rosch et al. 1976**: nine taxonomies, 3 basics each, 2 subordinates per basic. These are from memory: I could
not render rosch76.pdf in cobweb-psych-src (no pdftoppm). I am fairly confident of the basics and less so of
the subordinates (verify all).

| Superordinate | Basic (verify) | Subordinates I recall (verify) |
|---|---|---|
| musical instrument | guitar, piano, drum | folk/classical guitar; grand/upright piano; kettle/bass drum |
| fruit | apple, peach, grapes | Delicious/McIntosh; freestone/cling; Concord/green seedless |
| tool | hammer, saw, screwdriver | ball-peen/claw; hack/cross-cutting; Phillips/regular |
| clothing | pants, socks, shirt | Levis/double-knit; knee/ankle; dress/knit shirt |
| furniture | table, lamp, chair | kitchen/dining; floor/desk; kitchen/living-room |
| vehicle | car, bus, truck | sports car/four-door sedan; city/cross-country; pickup/tractor-trailer |
| tree, bird, fish | maple, birch, oak; cardinal, eagle, sparrow; bass, trout, salmon | not recalled |

For the biological taxonomies, Rosch's subjects behaved as if *tree/bird/fish* were the basic level (verify).

**Rosch & Mervis 1975**: furniture, vehicle, fruit, weapon, vegetable, clothing; 20 items each, with
typicality ranks (Rosch 1975) and family-resemblance scores from attribute listings (verify). The ranked lists
are transcribed from the paper, not recalled. **Jolicoeur, Gluck & Kosslyn 1984**: typical vs atypical members
(verify items). **Tanaka & Taylor 1991**: dog and bird experts, three-level verification (verify N, items).
**Murphy & Smith 1982**: artificial tools (cobweb-psych smith_and_murphy_exp1.py), so they run on MPI3D as
the *learned*-hierarchy basic level. **Mervis & Crisafi 1982**: children sort basic triads before superordinate
ones (verify); exploratory only.

## 2. Image source and WordNet mismatches

ImageNet-1k is local, with ~1,300 photos per class. THINGS (1,854 concepts, ~12 images each, verify) is not on
disk and is too small to train on. Its typicality norms (THINGSplus, verify) make it a secondary test set.
ImageNet-21k would have Rosch's exact subordinates but is not available.

Rosch 1976 in ImageNet-1k (estimates; confirm with a WordNet script before registering):

| Taxonomy | Basics with >= 1 IN-1k synset | Rosch subordinates present |
|---|---|---|
| vehicle | car (sports car, cab, limousine, jeep...), bus (school bus, trolleybus, minibus), truck (pickup, trailer truck, tow truck...) | sports car, pickup, tractor-trailer |
| furniture | chair (folding, rocking, barber), table (dining table), lamp (table lamp) | none |
| musical instrument | guitar (acoustic, electric), piano (grand, upright), drum | grand, upright |
| clothing | pants (jean), socks (sock), shirt (jersey) | none |
| tool | hammer, screwdriver, saw (chain saw only) | none |
| fruit / bird / fish | apple (Granny Smith); eagle (bald eagle); salmon (coho) | none |
| tree | none (verify) | none |

About 15 of 27 basics and 6 of 54 subordinates survive. Decision: keep Rosch's *basics* and use their IN-1k
WordNet children as subordinates; the human comparison is by effect direction, so exact items are not needed.
For RM75, furniture, vehicle and clothing each have ~15 of 20 items in IN-1k (studio couch, bookcase, desk,
four-poster, mirror, wall clock; moped, streetcar, tractor, tank, airship, canoe...; verify each). Fruit,
vegetable and weapon have only 5-7, so typicality uses the first three.

Where WordNet disagrees with the psychology:
- **Depth is not level.** Basic categories sit at different WordNet depths, and nodes such as canine,
  placental and passerine have no psychological standing.
- **Membership.** WordNet puts lamp under "source of illumination", not furniture (verify). Fruit has separate
  edible and botanical senses, and RM75 counts tomato and olive as fruit (verify).
- **IN-1k leaves mix levels.** Hammer and drum are basic; Granny Smith and the 118 dog breeds are
  subordinate. Dogs make up ~12% of IN-1k, so a model trained on all of it is already a "dog expert".
Rule: the psychological taxonomy defines the levels, WordNet only supplies the synsets, and every reassignment
goes into a registered table.

## 3. The learner

| Option | Leakage | Compute | Development story | Verdict |
|---|---|---|---|---|
| A. Own unconditional EDM U-Net, 64px, from scratch on an unlabeled subset | none from labels (only curation) | ~2 A40-days + ~1 for expertise; cheap readouts | unlabeled exposure -> naming -> lab, as in track 1 | **recommended** |
| B. EDM ImageNet-64 conditional (public) | trained on the 1000 leaf labels; no null token? (verify) | none; same preconditioning as dpsych/edm.py | already "adult" | reference only |
| C. ADM-256 unconditional (guided-diffusion, verify) | no labels | 256px, ~10x+ cost; expertise fine-tune costly | good | fallback |
| D. DiT-XL/2-256 / EDM2-512 latent | label-trained | large; hard to fit 4 h jobs | weak | rejected |

Reasons for A: (1) it uses the same learner, estimator (R2) and token learning (R3, params=emb) as track 1, so
both tracks report one model; (2) we control the development corpus, which the expertise manipulation needs;
(3) no label is ever trained into the network, so the lab phase can use any grouping.

Subset: ~250 IN-1k classes covering §2, balanced per superordinate (dogs and birds capped at 16 classes each),
~325k images, 200k steps at batch 128, self-resuming on overcap. Phases: **development** (unconditional, null
token) -> **naming** (one token per sup/basic/sub concept, params=emb, equal images per token at every level)
-> **lab** (new tokens for arbitrary groupings, trial by trial as in track 1). Readouts use ILSVRC *val*
photos, which development never saw. The main readouts are repeated with B, where a basic posterior is the
sum of its leaf posteriors. B was trained on leaf (subordinate) labels, so a basic-level peak there is a
conservative result.

## 4. Per experiment

| cobweb-psych experiment | Everyday instantiation (dimension -> values) | Human comparison | Verdict |
|---|---|---|---|
| Central tendency (MS78) | 2x2 collage; each binary dimension = the basic category in one tile (dog/cat, car/bus...) with a fresh photo each trial | MS78 exp2 item P(A), Spearman | forced; MPI3D primary, collage as appendix |
| Specific instance (HR77) | 3 tiles x 4 basic categories; the "name" = one specific photo | HR77 classification + recognition ranks | forced; no defined prototype in natural images; MPI3D primary |
| Prototype-exemplar transition (SM98) | 6 binary dimensions need 6 tiles (10px at 64x64) | SM98 segment curves | **MPI3D only** |
| SHJ I-VI | 3 tiles | SHJ type ordering | **MPI3D only**: the ordering depends on dimension separability (verify Nosofsky & Palmeri 1996), which collages change |
| Base rate (H&V76 category size; M&E88 inverse base rate) | lab categories of 3/6/9 photos, "distortion" = 1 vs 3 subordinates; two-object photos (dog+chair -> A common, dog+lamp -> B rare; test chair+lamp) | transfer rises with size, more for high variability (verify); rare choice on the conflict pair | semi-natural; both tracks |
| Basic-level advantage | Rosch 76 basics on IN-1k (known categories); MS82 on MPI3D (learned) | Rosch 76 verification; MS82 | **natural; headline** |
| Category-label feedback (H&C84) | 3 novel categories built from unfamiliar subordinates, feedback vs none x low/mixed variability; "no feedback" = lab-context token + self-labelling (an added assumption) | feedback helps most for high distortion (verify) | semi-natural; secondary |
| Correlated features (Medin et al. 82) | needs independently controlled binary features with a set correlation | preference for correlation-preserving items | **MPI3D only** |
| Fan effect | object (person role) x scene (location role, Places365) pairs | RT rises with fan (no RT in the model) | forced and not a categorization effect; MPI3D (shape x background) or drop |
| Probability matching (G&B88) | 4 probabilistic binary cues | choice proportion approx. P(category given pattern) (verify) | **MPI3D only** |

Collage designs need collages in development (e.g., 25% of batches, registered); otherwise they are out of
distribution.

**Effects only this track can test**, with noise level read as abstraction level (2609.13047):

| Effect | Design | Prediction |
|---|---|---|
| Basic-level advantage (Rosch 76) | three-level verification on held-out photos | entry concept = argmax over the path of held-out D (Eq. 13) is basic; the peak sigma of D_sigma is ordered sup > basic > sub |
| Expertise shift (T&T 91) | dog-expert and bird-expert models (development fine-tuned with held-out breeds/species) crossed with dog and bird photos | more data resolves finer modes at higher sigma, so the entry level drops to the subordinate and the sub-minus-basic gap shrinks only in the expert domain |
| Typicality / family resemblance (RM75) | basics within furniture, vehicle, clothing | typicality = mean pmi(x; superordinate); family resemblance = closeness to the high-noise mode, so agreement with human typicality peaks in the high-sigma band and falls at low sigma |
| Entry-level shift (JGK84) | typical vs atypical members (robin vs ostrich, king penguin; all in IN-1k) | atypical members form their own mode, split off at high sigma, so their entry level is the subordinate |
| Rapid superordinate advantage (Macé et al. 2009) | go/no-go, animal vs bird/dog, speeded readout | coarse-to-fine evidence crosses the bound first for superordinate contrasts. Speeded reading favours the superordinate and full reading the basic: one hierarchy produces both results, which is the paper's reconciliation. |
| Development (M&C82, exploratory) | naming tokens at development checkpoints | coarse-to-fine learning predicts superordinate distinctions first, against the basic-first result (verify); a risky prediction |

## 5. Measures

Notation: pmi_sigma(x;c) = w(sigma)[err(x;sigma,null) - err(x;sigma,c)] with shared noise. pmi(x;c) is the
sum over the R2 grid.

| Readout | Definition | Human statistic |
|---|---|---|
| Level posterior | p(c given x) among same-level siblings (R2 diffusion classifier); proportion of 32 photos | accuracy ordering across levels |
| Entry level | argmax over sup/basic/sub of held-out D(c) = mean pmi (2609.13047 Eq. 13-16); secondary: p(c)D(c), the Corter & Gluck 1992 CU analog | proportion of items with a basic entry level, per taxonomy (Rosch 76: basic in 6/6 nonbiological; verify); JGK84: chi-square on atypical vs typical entry levels |
| Noise bands | D_sigma(level) curves; accuracy using a single band | peak-sigma ordering (mechanism; no human statistic) |
| Decision time | the number of sigma terms, from high to low, until the cumulative target-vs-foil log-ratio crosses bound B (B fixed on a calibration split) | sign of the level differences: T&T91 expertise x level interaction; Macé 09 sup < basic |
| Typicality | mean pmi(x; S) over a basic category's photos | Spearman rho with RM75 / Rosch 1975 ranks per superordinate; also with RM75 family-resemblance scores |

Cobweb runs side by side on the same photos, as in track 1, with basic levels compared as in 2609.13047.

## 6. Risks and order of work

Risks: (1) held-out D may rise monotonically with specificity, since the interior peak depends on held-out
variance; if so, report it alongside the registered p(c)D(c). (2) A weak 64px model may put subordinates at
chance; fall back to C, then B. (3) Dog bias in the base model; the class caps handle it. (4) Item lists from
memory; transcribe RM75, JGK84, T&T91 and Macé 09 before running anything. (5) Leakage from ImageNet's
class-wise curation; state it in the paper.

Order: feasibility (below) -> register R6 (subset, naming exposure, B, readouts) -> development 200k ->
naming -> basic level + typicality -> entry level -> Macé -> expertise fine-tunes -> semi-natural designs ->
Mervis-Crisafi checkpoints.

**Feasibility, one day on one A40 (~12 h):**
1. CPU job: a 64px IN-1k subset (~60k images) holding the cobweb-psych toy hierarchy, which maps almost 1:1:
   animal{dog{German shepherd, beagle}, cat{Siamese, Persian}}, vehicle{car{sports car, jeep}, boat{schooner,
   canoe}}, plus ~40 filler classes from the same superordinates.
2. Unconditional R1 model, 2 x 4 h jobs (~40k steps).
3. Naming: 14 tokens (2 sup, 4 basic, 8 sub), params=emb, 256 images each (~1 h).
4. Readouts on ILSVRC val (50 per class): 2-way accuracy per level, per-band accuracy, held-out D per level.

Go criteria (register first): sup >= .90, basic >= .75, sub above .5 and below basic; peak sigma ordered
sup >= basic >= sub. On failure: train longer or move to 128px; failing that, option C.

## T2 plan (2026-12-03, proposed; awaiting user approval of the outside model)
User: the taxonomy track is essential. Measured weakness: our own taxonomy model (22M params, 30k steps, 67k photos)
gives near-chance basic/subordinate readouts with every learner tried (T1: R10 .58/.35/.22; R12 .66/.52/.37;
pixel+spread .65/.42/.27); its representation does not carry category structure across natural variation.
Principle: development = a lifetime of everyday visual experience, so the developed model is a strong
UNCONDITIONAL diffusion model trained on ImageNet-1k train images without labels: OpenAI improved-diffusion
imagenet64_uncond_100M_1500K (Nichol & Dhariwal 2021; cosine schedule, 4000 steps, learned sigma; MIT license).
No labels enter development; test photographs are ImageNet val (never trained on).
Protocol: (1) wrap the model in the EDM interface (D(x; sigma), bottleneck hook) and check denoising MSE against
ours; (2) EXPLORATION on a matched filler hierarchy disjoint from the T1 classes: animal{bird: bald eagle,
flamingo; fish: goldfish, great white shark}, vehicle{truck: fire engine, tow truck; bus: school bus, trolleybus},
comparing readouts (pixel + glimpse spread; bottleneck + glimpse spread); (3) register the chosen readout;
(4) ONE confirmation run of T1 on the 8 core classes with the registered go criteria.

## T3 (2026-12-03, user: "follow the procedure presented here, notice how basic levels are apparent")
The taxonomy track's primary analysis follows arXiv 2609.13047v2 Sec. 3.2/3.4/4.2 exactly (scripts/basic_level.py):
mode paths by score ascent to the fixed point D(x*) = x* at each noise level, local diagonal Gaussians from the
denoiser Jacobian (Hutchinson, exact JVPs), distinctiveness curve = mean held-out log p(x0 | c), basic level = its
interior peak sigma*; modes at sigma* = basic-level prototypes. Added readouts: nearest-mode label agreement per
level (superordinate/basic/subordinate) and the per-photograph argmax level (Eq. 13). Run on all 52 taxonomy classes
(20 val photographs each) for the pretrained ImageNet-64 model (T2) and our own taxo_dev. T1 (labelled lab learning)
stays as a secondary analysis.
T3 addendum (same day, before any result; user pointed to Teachable-AI-Lab/diffusion-concept-decomposition and the
taxonomy extraction of 2609.13047 Sec. 4.1): the diffusion taxonomy is extracted bottom-up by the merge path:
modes within the variance threshold d^2 < tr Sigma_i + tr Sigma_j are one concept, merges persist upward (parents
contain children). Per level: number of concepts and ARI with the superordinate / basic / subordinate partitions.
Conclusion sought: the extracted tree's best match moves sub -> basic -> sup as sigma rises, and at the
distinctiveness peak sigma* the concepts match the human BASIC partition best (the Rosch basic level). Mode ascent
here is the fixed-point form of score ascent (x <- x + gamma (D - x) = x + gamma sigma^2 s); 2605.07078 and the repo
use Adam on the same objective; convergence is logged per level.
T3 deviation (2026-12-03, measured, before any taxonomy result): Eq. 9's Laplace covariance sigma^2 dD/dx at the
mode is unusable with trained networks: scripts/debug_modevar.py (pretrained ImageNet-64, 64 val photos, 16 levels)
finds tr(dD/dx)/d at the converged fixed points NEGATIVE at every level (-0.29 at sigma .02 to -0.02 at sigma 20),
while at the noisy observation it is positive (.44 to .0008; JVP = finite differences to 4 decimals). Unclamped
ascent also leaves the data range at high noise (mean squared photo-to-mode distance 20.8 at sigma 20). Changes:
concept variance = isotropic Tweedie posterior variance of the observation, v_c = sigma^2 tr(dD/dx)(x_sigma) / d;
modes clamped to [-1, 1] (modes of the smoothed data density lie in the data's convex hull; the decomposition repo
clamps likewise).

## S1 sanity check (2026-12-03): does our basic_level.py reproduce 2609.13047 in the paper's own setting?
Reason: on ImageNet (pretrained and own model) the extracted concepts never align with human levels (tree ARI ~0;
nearest-mode label agreement highest at the lowest noise and falling). Before blaming pixel-space natural images,
rule out our pipeline. Same EDM U-Net recipe (ch 96, unconditional, 20k steps) on MNIST and Fashion-MNIST train
(28 -> 64 bilinear, 3 channels); scripts/basic_level.py unchanged on 50 test images per class. Expected if the
pipeline is right: distinctiveness peak at an intermediate level (paper: DDPM t ~ 150, sigma ~ 0.5) where the
extracted concepts align with the 10 classes (high ARI / nearest-mode agreement).

### T3 outcome (2026-12-03): no human-aligned basic level in pixel-space ImageNet modes
results/basic_level_{idiff,taxo_dev}_all.json (52 classes x 20 val photos). Pretrained ImageNet-64 model: merge-path
tree ARI with superordinate / basic / subordinate <= .007 at every level (1040 singletons up to sigma .2; 296
concepts at .5, 13 at .8, 2 at 1.26, 1 from 2); nearest-mode label agreement highest at the lowest noise (.65 / .17
/ .07; chance .50 / .086 / .018) and falling to .48 / .12 / .02; distinctiveness bump near sigma .2, rising again at
high noise where the variances degenerate. Own taxo_dev: ARI <= .015, same pattern. Concepts merge by global
color/layout, never by category. S1 (MNIST / Fashion-MNIST, the paper's setting) decides whether the pipeline or
pixel-space natural images is responsible.

## T4 (2026-12-03, user: "find and replicate Zekun's methods precisely"; "if we're able to find pretrained models we
## absolutely should use them")
Procedure = Zekun Wang's dccg discovery code, vendored verbatim (dpsych/zw_core.py), driven by scripts/zw_basic_level.py.
S1 (MNIST / Fashion-MNIST, our EDM models, step-5k checkpoints): class-level modes (nearest-mode same class .81-.90 /
.59-.72, chance .10), tree ARI .10 / .25 at t 100-150, no interior LL/MI peak in dccg's convolved x_t-space LL (x0-space
LL0 added afterwards). Pixel-space ImageNet-64 (pretrained improved-diffusion): nearest-mode basic .10-.15 (chance .086),
ARI <= .017. Latent model: EDM2-S unconditional ImageNet-512 (Karras et al. 2024, edm2-img512-s-uncond-2147483-0.070,
trained without labels on SD-VAE latents 4x64x64; EDM2 code kept outside the repo, CC BY-NC-SA), same 52 classes x 10
val photos re-read at 512 px; modes clamped to the encoded data range (dccg's [-1, 1] is the pixel range).
T4 results + merge rule (2026-12-03): MNIST final model: nearest-mode same digit .83-.86 through t 200 (chance .10);
Fashion-MNIST .71 through t 100; EDM2-S latent ImageNet: basic .19 -> .08 by t 75 (chance .086), i.e. SD-VAE latents
carry no more category structure than pixels. No interior LL / LL0 / MI peak in any model. The Laplace-variance merge
threshold fails in latent space (dccg variance hits its 1e-6 floor at low t: one concept at t 10). Merge rule changed
to the scale-space criterion ||c_a - c_b|| <= 2 sqrt(1 - ab) (parameter-free); modes now saved per level so trees can
be rebuilt offline. Open: the 2609.13047 Fig. 2 distinctiveness script is not in any repo we have (asked the user to
request it from Zekun).
T4b (same day, user approved installing timm + einops into the dpsych env): pretrained RCG representation diffusion
(Li, Katabi & He 2024; unconditional RDM over 256-d MoCo v3 ViT-B representations, trained on ImageNet without labels;
code + weights outside the repo, dpsych/rcg_adapter.py follows RCG's get_input exactly). Same 52 classes x 20 val photos
at 256 px; dccg discovery unchanged; scale-space merge rule; modes clamped to the data range. Purpose: does a semantic
representation space give the human basic level where pixels (improved-diffusion) and SD-VAE latents (EDM2) do not?

### T4b outcome (2026-12-03): a human-aligned taxonomy in a pretrained representation diffusion model
results/zw_basic_rcg.json (RCG RDM, unconditional, MoCo v3 ViT-B reps; 52 classes x 20 val photos; dccg ascent; scale-
space merge). Nearest-mode same basic label .89-.92 through t 400 (chance .086; pixels .15, SD-VAE latents .19). Tree
ARI with subordinate rises .03 (t 10) -> .62 (t 400), basic .006 -> .40 (t 500), superordinate <= .054: the best-matching
human level moves sub -> basic as noise rises. At t 500 the 95 concepts are basic-level categories (cars 92% car, boats
100%, cats 98%, trucks 100%, aircraft 100%, buses, steam trains; figures/taxonomy_rcg_t500.png). Everything merges at
t 500-600 (95 -> 39 -> 1) without an animal/vehicle stage; fine grid running (zw_basic_rcg_fine). Distinctiveness: LL0
has an interior local maximum at t ~100 but its global maximum is at t 10; MI is monotone (open, see the Fig. 2 script
request). Comparison table: pixels (improved-diffusion) and SD-VAE latents (EDM2-S) show no category structure.
