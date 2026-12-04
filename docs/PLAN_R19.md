# R19 (proposed 2026-12-04): the diffusion model is the participant

User 2026-12-04: "I want the trained model's structure to be the result everywhere! ... Want to use the diffusion model
through and through - maybe this means designing an experimental protocol that is geared towards showcasing these
effects in the diffusion model over the course of training." Goal of the paper: neural networks can show classic
psychological effects with naturalistic data; diffusion models, through their similarity to Cobweb, show the
prototype / exemplar dichotomy.

## Idea
Pretraining = the prior (development on naturalistic photos). The experiment = training the same network on the study
trials, block by block, as a participant. Responses, the concept hierarchy and every effect are read from the network
itself at each point of training. Cobweb correspondence (2609.13047): noise level = tree depth; the modes of the noisy
marginals = concepts. What R16-R18 established about Cobweb's SM98 mechanism becomes the prediction for the network:
- prototype / exemplar = high / low noise: at high noise the class-conditional denoiser returns category means
  (prototypes), at low noise it reproduces studied photos (exemplars);
- the transition over learning = coarse-to-fine training dynamics: networks fit shared (low-frequency, high-noise)
  structure first and individual items late, so early in training the exception is pulled to its look-alike category's
  mean, later it is memorised - the network counterpart of alpha (a sparse concept deferring to the prior until its own
  evidence dominates);
- the pull toward the prior = how far fine-tuning may move from the pretrained weights (learning rate, steps per exposure,
  optional penalty toward the pretrained weights) - reported as a sweep, never selected per experiment.

## Protocol (one simulated participant = one training run)
1. Model: the developed MPI3D model (prior) with a label pathway added: a learned label embedding, zero-initialised so
   the model starts exactly at its unconditional prior; null label kept (classifier-free style) so p(x) and p(x|c) are
   both available. Alternative arm: the same architecture trained from scratch on the same development data with labels
   absent (identical prior, no label pathway bias).
2. Study trial = one gradient update batch on that photograph with its label (k noise levels sampled across the schedule;
   k and learning rate fixed once on the rule1d calibration task, as all registered parameters).
3. Response before feedback = the network's own posterior: p(c|x) proportional to p(c) exp(-E_t,eps w_t ||eps -
   eps_theta(x_t, t, c)||^2) (diffusion classifier = class-conditional ELBO), reported per noise level as well (high-noise
   evidence = prototype route, low-noise = exemplar route).
4. Structure read-out every segment: Zekun's dccg mode ascent on the conditional and unconditional model at each noise
   level for all study items -> the model's item hierarchy (which items share a mode at which noise level). Figures:
   the hierarchy at segment 1 / 5 / 10 (the exception inside the other category's mode early, its own branch late).
5. Designs: SM98 (NLS), SM98 LS, SM98 Exp 3 (4-D) first; then MS78, HR77, SHJ, HV76, HC84, CF82, GB88, ME88, fan,
   basic-level verification - all with the same model and protocol.

## Controls
- untrained network (no prior) with the same training: predicts no prototype phase from the prior;
- frozen backbone (only the label embedding learns) vs full fine-tuning: where the change lives;
- shuffled labels; LS structure; 4-D Exp 3 (exemplar from the start);
- step-size / steps-per-exposure sweep (the alpha analog), reported not selected;
- noise-level read-out: high-noise-only vs low-noise-only classifier (prototype vs exemplar route);
- Nosofsky & Zaki response rule: posterior matching vs response scaling.

## Cost and risks
Per participant: 560 exposures x k = 8 steps on a 64 x 64 U-Net (~4.5k steps) + 10 probes of 14 items over ~20 noise
levels: roughly 10-15 min on an A40; 16 participants per condition ~3-4 GPU-h. Risk: the label pathway learning too
slowly in few steps (the 2026-12-02 failure used an untrained pathway inside a pretrained model with very few steps);
mitigation: a calibration on rule1d first (must learn > .6), the zero-initialised embedding, and a smaller learning-rate
sweep. Risk: stimulus variation (photo-to-photo nuisance) - start with fixed photos (as the originals), then varied.
