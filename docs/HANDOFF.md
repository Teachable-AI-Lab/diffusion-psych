# Handoff: diffusion-psych (2026-12-05, 12:45 EST)

Details: [OVERVIEW.md](OVERVIEW.md) (system, assumptions, protocol per experiment, effects, figures) and
[REGISTRY.md](REGISTRY.md) (every setting, result and bug, in order).

## Running right now (SLURM, overcap; jobs `r19nf_*`)

The HC84 no-feedback cells are being rerun for both network learners after a bug fix. Each cell is split into
participants 0–11 and 12–23. At 12:43, 14 jobs were running, about 2.7 min per participant, roughly 15–30 min to go:

| Cell | Per-band tokens (tag `r19d_f0.01`) | One token (tag `r19_D`) |
|---|---|---|
| hc84_nofeedback_low | 22/24 | 24/24 (done) |
| hc84_nofeedback_medium | 20/24 | 21/24 |
| hc84_nofeedback_high | 14/24 | 13/24 |
| hc84_nofeedback_mixed | 17/24 | 17/24 |

**The bug.** Without feedback, `DiffusionLearner.study(photo, None)` trained only the lab-context token. The category
tokens never moved, so every test answer was exactly 1/3. Label matching after the fact then turned chance into
"passes".

**The fixes.**
- `scripts/run_experiment.py` `Adapter.study`: without feedback, the network samples a label from its own posterior
  and trains that token.
- `scripts/analyze.py` `matched_chance`: the chance check now uses the label-matched chance level (.42, not .33). The
  old results fail it, as they should.
- The faulty results are kept in `results/hc84_nofeedback_*/diffusion_canonical_<tag>_nofbbug`.

**Resuming.** Overcap jobs may be preempted; they requeue and skip finished participants. If a cell is incomplete
once the queue is empty, resubmit with `--subjects a:b` (command pattern in REGISTRY, 2026-12-05).

**When they finish** (`squeue -u ksingara3 | grep r19nf` is empty), score them on a compute node, not the login node:
```
python scripts/analyze.py --tag r19d_f0.01 --learners diffusion --conditions canonical --designs <all designs>
python scripts/analyze.py --tag r19_D      --learners diffusion --conditions canonical --designs <all designs>
```
Use the design list from the last analysis call in REGISTRY. Then do three things:
- add the no-feedback rows to OVERVIEW.md;
- copy the figures `figures/hc84_nofeedback_*_canonical.png` into `docs/overview/<tag>/`;
- commit and push.

No other jobs of this project are running. The `pp_*`, `case_*` and `cs_*` jobs in the queue belong to other projects.

## Where we are

- **System.**
  - An EDM U-Net (pixel space, 64×64, 96 channels, 60k steps) is trained without labels on 80% of MPI3D-real. It
    is the frozen prior: the "developed" network.
  - One simulated participant = one training run of that network on the experiment's trials. Each category is a
    learned token, and a trial is 8 Adam steps (lr 1e-2).
  - Responses are the network's own posterior from denoising (diffusion classifier), sampled.
- **Recommended learner (pending your decision): per-band tokens.** A coarse token serves σ ≥ 1; a fine token serves
  σ < 1 and moves ρ = .01 of each update. This is the network analog of Cobweb's α. It was chosen on SM98 and then
  fixed for all designs.
- **Scores without the no-feedback cells:** per-band tokens 39/46 checks, one token per category (setting D) 33/46.
- **Effects shown with per-band tokens:**
  - SM98 prototype→exemplar transition: the exception is misclassified for 6 segments, then crosses at segment 7.
    The controls hold: no cost in the linearly separable set, slower learning with shuffled labels.
  - Prototype and exemplar routes inside one network: the high-noise band acts as a prototype classifier, the
    low-noise band as an exemplar classifier.
  - HR77: the never-seen prototype is classified best; frequency raises recognition but not classification.
  - SHJ: learning curves correlate .82–.98 with the human curves.
  - HV76 and HC84 (with feedback): distortion gradient and category-size effects.
  - CF82 Exp 1 and 4, and part of MS78.
- **Not shown, or traded off:**
  - Per-band tokens respect base rates. They lose GB88 base-rate neglect and ME88's inverse base-rate effect, which
    the one-token network shows.
  - SHJ: Type II is not easier than III–V.
  - MS78: the prototype items are not the most accurate.
  - CF82 Exp 3: the conflict pairs fail.

## How we got here

1. **Dec 2: setup.**
   - New repo; the development model; every cobweb-psych design mapped onto physical factors.
   - Gradient learning of label tokens failed at first, so labels were attached to the frozen model's prototypes
     with Cobweb's inference rule.
   - The ImageNet taxonomy track failed feasibility in pixel space.
2. **Dec 3: learners that read out of the frozen model.** Tried bottleneck features, perceptual-noise sweeps, and
   mode-basin concepts with α-style smoothing. Many effects passed; the SM98 transition always failed.
3. **Dec 3–4: Cobweb ported 1:1, then Gaussian Cobweb.**
   - On physical-factor features this reproduces Cobweb, SM98 included (49/62).
   - On diffusion features it fails: the representation does not split into separate per-feature attributes.
4. **Dec 4–5: "the trained model's structure is the result everywhere".**
   - The network is now the participant.
   - Token learning works at lr 1e-2 with 8 steps.
   - Per-band tokens give the SM98 transition.
   - Every design was run under both learner settings.

## Shift from the initial message (2026-12-02)

The initial goal: diffusion models as efficient proxies for human category effects with naturalistic stimuli, built
on the Cobweb–diffusion equivalence. Two contributions: (1) a naturalistic, large-scale experimental regime "similar
to how humans develop"; (2) diffusion models replicating the effects "through the equivariance we've already
established", reproducing the original papers' graphs. Wider aim: neurosymbolic pairs that explain effects of the
mind.

| Initial plan | Now |
|---|---|
| (1) Naturalistic, large-scale regime | Partly kept. The stimuli are real photographs and the development phase is a real prior, but the world is narrow (one robot-arm scene). The large-scale basic-level study (ImageNet) is not done. |
| (2) Replication through the equivalence | Changed most. Extracting the model's hierarchy and running Cobweb rules over it never produced SM98. Now the network learns the experiment itself; the equivalence explains the result (noise level ≈ tree depth, slow detail tokens ≈ α). |
| Original graphs | In progress. Analysis figures exist for every design; paper figures wait on the learner choice. |
| "Surefire" | Mostly holds, with caveats to report: not every effect replicates; base rates are a trade-off; per-band tokens are an added mechanism, chosen on SM98. |
| Neurosymbolic pairs | Strongest point: Cobweb's α has a network counterpart that gives the same transition, and both routes are visible inside one network. |

## Open

- **Your decision:** which learner the paper uses throughout. Recommended: per-band tokens at ρ = .01, with the
  one-token network as the comparison. Until you decide, the manuscript (`paper/cogsci27/main.tex`) and its
  `\pending` items are unchanged.
- **Finish:** score the no-feedback reruns (above).
- **Not started:**
  - the basic-level section;
  - controls: untrained-network prior, response scaling (Nosofsky & Zaki), sequential dependence (Palmeri &
    Flanery), SM98 Exp 3 four-dimension control (item codes still to be verified).
