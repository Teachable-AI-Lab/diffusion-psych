# diffusion-psych: where we are (2026-12-05)

Goal: show that a neural network, trained on naturalistic photographs, reproduces classic category-learning effects.
Diffusion models fit this well because of their similarity to Cobweb: noise level plays the role of tree depth. No
human data is collected; human numbers come from the original papers.

## 1. The system

- **Stimuli.** MPI3D-real photographs of one object on a robot arm (factors: color, shape, size, horizontal and
  vertical position, camera, background). 80% of the photographs are for development; the experiments use only
  the other 20%.
- **Prior (development).** An EDM U-Net in pixel space (64×64, 96 base channels), trained without labels on the
  development split (about 60k steps; parameter count still to be confirmed). It has seen every factor combination
  before any experiment, as adults have seen colored shapes. It stays **frozen** during experiments.
- **Participant.** One simulated participant is one training run of that network on the experiment's trials.
  Each category is a new **label token**, initialised as the null (unconditional) token, so the network starts at
  its prior.
- **Study trial.** 8 Adam steps (lr 1e-2, optimizer reset each trial) on the denoising loss of the photograph under
  its category token. The lab-context token is trained alongside. Only tokens change.
- **Response.** The network's own class posterior (diffusion classifier): an ELBO from denoising errors over 24
  log-spaced noise levels, σ = 0.01 to 20. Responses are sampled from the posterior (probability matching).
- **Recognition / familiarity.** log p(x | lab-context token) − log p₀(x | null token).
- **Prototype and exemplar routes inside one network.** Reading out only the high-noise band (σ > 1) gives a
  prototype classifier; only the low-noise band (σ < .1) gives an exemplar classifier (panel d below).
- **Per-band tokens (R19d, recommended learner).** Each category gets a coarse token, used at σ ≥ 1, and a fine
  token, used at σ < 1. The fine token moves ρ = .01 of each Adam step, so coarse structure is learned before item
  detail. This is the network analog of Cobweb's α, which makes a sparse concept defer to its prior until its own
  evidence dominates. ρ = 1 gives the single-token network (**setting D**).

![SM98 training photographs](overview/stimuli_sm98.png)
*SM98's 14 training items as one participant sees them: six binary dimensions mapped to six object factors.*

## 2. Assumptions we make

- **Prior.** The frozen, label-free pretrained network stands in for a lifetime of perception. Learning a category
  means learning a condition vector (token), not changing weights. Full fine-tuning at small learning rates stayed
  at chance in calibration.
- **Noise level ≈ Cobweb tree depth.** High noise = broad concepts (prototypes); low noise = instances (exemplars).
- **Fixed learner settings.** Trial = 8 steps at lr 1e-2, from a calibration on a never-reported one-dimension rule
  task. Split σ = 1 and ρ = .01 were **chosen on SM98** and then applied unchanged to every design; never tuned
  per experiment. The ρ sweep (1, .3, .1, .03, .01) is reported.
- **Faithful stimuli.**
  - Each abstract dimension maps to one object factor, counterbalanced across participants. All other factors stay
    fixed for a participant, so items differ only in the abstract dimensions.
  - Canonical condition: one fixed photograph per item. Varied condition: a fresh photograph per presentation.
  - SM98 uses a 6th factor built from horizontal half × offset (`hhalf`, `hoff`).
- **Encoding absent cues.** "Absent" or "unknown" cues are shown as factor value 0, because a photograph always shows
  some value. For GB88, the single-symptom test is marginalised over the 15 studied patterns.
- **Procedures copied from the originals.** Number of participants, blocks, criteria and feedback match the original
  study or cobweb-psych's port. ME88's N = 32 and its block structure are still marked "verify".
- **Probability matching.** Responses are samples from the posterior (Nosofsky & Zaki's response-scaling variant is
  a planned control).

## 3. Network protocol per experiment

| Design | Abstract structure → photos | Training | Test / read-out | N |
|---|---|---|---|---|
| **SM98** Smith & Minda 1998, NLS | 6 binary dims → color, shape, size, hhalf, hoff, vertical; 7 items/category incl. 1 exception | 40 blocks of 14 with feedback = 10 segments | P(A) per item after every segment (probe, no learning); band read-outs | 16 |
| SM98 controls | LS item set (no exceptions); shuffled labels | same | same | 16 each |
| **HR77** Hayes-Roth ×2 1977 | 3 features (3 values) → color, shape, horizontal; hobby → background, redrawn each trial | original list with frequencies (×10 / ×1), feedback | P(Club 1) and familiarity for 28 items incl. never-seen prototypes | 54 |
| **MS78** Medin & Schaffer 1978 Exp 1/2 | 4 binary dims → shape, size, color, horizontal | runs until criterion (Exp 1: max 20 runs, 2 errorless; Exp 2: max 16, 1) | P(A) for old + new items, no feedback | 32 |
| **SHJ** Shepard et al. 1961, Types I–VI | 3 binary dims → 3 factors, counterbalanced | 24 blocks of 16 with feedback | learning curves vs Smith et al. 2004 | 32/type |
| **CF82** Medin et al. 1982 Exp 1/3 | 5 binary dims; 9 unlabelled cases | 5 shuffled epochs | forced choice by familiarity (correlated-consistent vs not) | 30 |
| **CF82 Exp 4** | 4 dims, Terrigitis / Midosis | 10 epochs with feedback | P(category) on all 16 patterns | 30 |
| **GB88** Gluck & Bower 1988 | 4 binary symptoms, 3:1 base rate | 250 trials with feedback | P(rare \| Sᵢ) vs neglect / normative curves | 20 |
| **ME88** Medin & Edelson 1988 | cues I, PC, PR → color, shape, size; 3:1 ratio | 15 blocks of (3 I+PC → C, 1 I+PR → R) | P(R) for PC+PR (inverse base rate), I alone | 32 |
| **HV76** Homa & Vosburgh 1976 | 3 prototypes in factor space; distortions L/M/H; category sizes 3/6/9 | until 2 errorless epochs (max 30); uniform-low or mixed | old, prototypes, 27 new (L/M/H), no feedback | 36 |
| **HC84** Homa & Cultice 1984 | as HV76; feedback × L/M/H/mixed | 8 epochs; no-feedback = the network labels itself | transfer set of 80 | 24/cell |

## 4. Effects we show

**Network with per-band tokens (ρ = .01) vs single token (setting D)**, all designs except the HC84 no-feedback cells:
**39/46 vs 33/46** checks. The no-feedback cells are being rerun after a bug fix (see the HC84 note below).

| Effect | ρ = .01 | Setting D |
|---|---|---|
| **SM98 prototype → exemplar transition** | ✅ 3/3: B exception misclassified 6 segments, crosses at segment 7; prototypes > standards | ✗ exceptions correct from segment 2 |
| SM98 LS control (no exception cost) / shuffled (slower) | ✅ / ✅ | — |
| **HR77 never-seen prototype classified best** | ✅ .68 vs .57–.62 | ✗ |
| **HR77 frequency raises recognition, not classification** | ✅ +2.72 / +.03 (humans +2.50 / +.07) | ✗ |
| SHJ learning curves vs human | ✅ ρ = .82–.98 | ρ = .72–.92 |
| SHJ I < II, III–V < VI | ✅ | ✅ |
| SHJ II < III–V | ✗ (both) | ✗ |
| MS78 Exp 1: novel A > novel B; item 15 hardest | ✅ (prototype items not best ✗) | same |
| MS78 Exp 2: item 7 > item 4 | ✗ | ✅ |
| CF82 Exp 1 correlated-feature preference | ✅ | ✅ (identical: familiarity uses the lab-context token, which per-band tokens do not touch) |
| CF82 Exp 4 | ✅ | ✅ |
| CF82 Exp 3 conflict pairs | ✗ (both) | ✗ |
| HV76 prototype > high distortions; accuracy falls with distortion | ✅ | ✅ |
| HV76 uniform-low: larger categories better on new items | ✅ .57/.66/.69 | ✗ reversed |
| HV76 mixed: prototype > high; accuracy falls with distortion; size effect | ✅ 3/3 (sizes .40/.60/.81) | ✅ 3/3 (.43/.49/.61) |
| ME88 shared cue follows base rate | ✅ .31 | ✗ .75 |
| **ME88 inverse base-rate effect** | ✗ .41 | ✅ .84 |
| **GB88 base-rate neglect** | ✗ near normative | ✅ |
| HC84 with feedback (low / medium / high / mixed) | ✅ 4/4 in every cell | 3/4 (size reversed) / 4/4 / 2/4 (no learning at high distortion) / 3/4 |
| HC84 without feedback | rerunning (bug fix) | rerunning (bug fix) |

**Reading of the trade-off.** The coarse (high-noise) tokens track category frequency. With the fine route slowed, the
network respects base rates: it gains HV76 category size and ME88's shared cue, and loses GB88 neglect and ME88's
inverse effect. The single-token network does the opposite. Recommendation: per-band tokens as the paper's one
learner, because it alone shows the SM98 transition and the HR77 prototype effect. Report setting D as the comparison
and the base-rate trade-off openly. **Your decision.**

## 5. Figures

### SM98: the transition, and the two routes inside the network
![SM98 network](../figures/sm98_network.png)
(a) Cobweb (published code); (b) single token; (c) per-band tokens ρ = .01; (d) high- vs low-noise band classifiers.

### HR77 (ρ = .01)
![HR77](overview/r19d_f0.01/hr77_canonical.png)

### SHJ learning curves (ρ = .01; dashed = human)
![SHJ](overview/r19d_f0.01/shj_all_canonical.png)

### MS78 Exp 1 and 2 (ρ = .01)
![MS78 exp1](overview/r19d_f0.01/ms78_exp1_canonical.png)
![MS78 exp2](overview/r19d_f0.01/ms78_exp2_canonical.png)

### HV76 uniform-low and mixed (ρ = .01)
![HV76](overview/r19d_f0.01/hv76_uniform_low_canonical.png)
![HV76 mixed](overview/r19d_f0.01/hv76_mixed_canonical.png)

### HC84 with feedback, low and mixed distortion (ρ = .01)
![HC84 low](overview/r19d_f0.01/hc84_feedback_low_canonical.png)
![HC84 mixed](overview/r19d_f0.01/hc84_feedback_mixed_canonical.png)

### Base-rate trade-off: GB88 and ME88, ρ = .01 (top) vs setting D (bottom)
![GB88 f.01](overview/r19d_f0.01/gb88_canonical.png)
![ME88 f.01](overview/r19d_f0.01/me88_canonical.png)
![GB88 D](overview/r19_D/gb88_canonical.png)
![ME88 D](overview/r19_D/me88_canonical.png)

### CF82 (ρ = .01; Exp 1/3 identical in both settings)
![CF82 exp1](overview/r19d_f0.01/cf82_exp1_correlated_canonical.png)
![CF82 exp3](overview/r19d_f0.01/cf82_exp3_canonical.png)
![CF82 exp4](overview/r19d_f0.01/cf82_exp4_canonical.png)

All setting-D figures are in `docs/overview/r19_D/`.

## 6. Open items

- Your choice of one learner (recommended: per-band tokens, ρ = .01). Then regenerate the paper figures and resolve
  the `\pending` items.
- HC84 no-feedback cells, both learners: rerunning after a bug fix. Without feedback, the network trained only the
  lab-context token, so its category tokens never moved: every answer was exactly 1/3, and the earlier "passes" came
  from labels matched after the fact. Now the network labels each photo by sampling its own posterior and trains that
  token. The chance check now uses the label-matched chance level (.42), which the old results fail.
- Basic-level section (ImageNet taxonomy, Wang et al. mode paths), not started under the network protocol.
- Controls not yet run: untrained-network prior; Nosofsky & Zaki response scaling; sequential dependence
  (Palmeri & Flanery); SM98 Exp 3 (4-D, should show no prototype phase).
- Mechanism background (non-network, R16–R18): Cobweb's α and mass-weighted read-out reproduce SM98 on oracle
  features but not on diffusion features. That is why the effect is now produced inside the network (R19d).
