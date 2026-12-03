# Registry of fixed settings and pre-registered rules

Everything here is fixed BEFORE any reported design is run. A change needs a measured weakness plus one principle,
a new entry with a date, and validation on held-out participants.

## R1 (2026-12-02): development model
EDM U-Net, ch=96, pixel space 64x64, unconditional (null token), 100k steps, batch 128, lr 2e-4, EMA 0.9995,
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
