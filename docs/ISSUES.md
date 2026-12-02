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
baseline. No paper links the diffusion ideal denoiser (a KDE) to GCM; that link looks open. We still need a
manual check of the CogSci 2024-26 proceedings and the Re-Align and CogInterp workshops.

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
