# diffusion-psych: classic categorization effects at naturalistic scale

Target: CogSci 2027 (deadline 2027-02-01, 6 pages + refs). Freeze results ~2027-01-10.
Template: MacLellan, Singaravadivelan, Lian, Wang & Langley, "A Rational Account of Categorization Based
on Information Theory" (arXiv 2603.29895): per experiment Human Study Design / Simulation Methodology /
Results and Discussion; simulated N = human N; signature effects + Spearman on item means vs human data.
Theory link: Wang, Singaravadivelan & MacLellan, "Diffusion Models and Concept Formation" (arXiv 2609.13047):
noise level = level of abstraction; mode Gaussians = node Gaussians; coarse-to-fine denoising = root-to-leaf
sort; basic level = peak of expected PMI over noise. Taxonomy extraction: Wang et al. (arXiv 2605.07078).
Cobweb reference code: Teachable-AI-Lab/cobweb-psych (cloned at ../cobweb-psych-src).

## Claims

C1 (dataset / regime). Classic category-learning designs can be instantiated in *naturalistic* stimuli whose
abstract dimensions are *physical* properties (form, size, color, position) of real photographed objects, with
many photographs per abstract item (no two trials show the same image, as in real experience). The learner
first "develops" by unsupervised exposure to the whole stimulus world, then learns the lab categories trial by
trial, exactly as in the original procedure.

C2 (model). A diffusion model, using only its own density (no added classifier head), reproduces the signature
human effects of these experiments, side by side with Cobweb on the same procedure, because both compute the
same thing (2609.13047): classification = which concept best explains the image (PMI), recognition = PMI of
the image with the study context, abstraction level = noise level.

C3 (mechanism, the "explanation of effects" payoff). Each effect is traced to one property of the diffusion
hierarchy, with a removal control:
- prototype vs exemplar behaviour = which noise band the decision reads (high noise = prototype, low = exemplar);
  the ideal denoiser of a finite set is a Gaussian KDE, i.e. an exemplar model with specificity 1/sigma.
- the Smith & Minda prototype-to-exemplar transition = diffusion's generalization-then-memorization learning
  dynamics (coarse structure is learned before instance detail).
- basic-level advantage = interior peak of expected PMI over noise level.

## Stimulus world (development corpus)

MPI3D-real (Gondal et al. 2019): 1,036,800 real 64x64 camera photographs of 3D-printed objects on a robot
arm. Factors: object color (6), object shape (6), object size (2), camera height (3), background color (3),
horizontal axis (40), vertical axis (40). Local copy: /coc/flash10/ksingara3/data/mpi3d/mpi3d_real.npz.
Why: real photographs (lighting, blur, occlusion by the arm), physically defined factors, large scale, and no
generated stimuli (a T2I-generated stimulus set would make a diffusion learner's success circular).
Phase 2 (natural categories, basic level): ImageNet/THINGS taxonomies with a pretrained ImageNet diffusion model.

Development split: hold out 10% of images (fixed seed) as the pool test photographs are drawn from, so no test
photograph was ever seen in development.

## Mapping each design onto physical factors

| Experiment | abstract dims | physical factors | nuisance (varies across photos of one item) |
|---|---|---|---|
| Medin & Schaffer 1978 E1, E2 | Form, Size, Color, Position (binary) | shape (2 of 6), size, color (2 of 6), horizontal half | background, camera height, vertical, exact horizontal |
| Hayes-Roth & Hayes-Roth 1977 | age, education, marital (4 values) + hobby (3) + name (unique) | color (4), shape (4), horizontal quarter (4); hobby = background (3) | vertical, camera height, exact horizontal (= unique "name") |
| Smith & Minda 1998 E2 (NLS) | 6 binary letters | color, shape, size, camera height (2 of 3), background (2 of 3), horizontal half | vertical, exact horizontal |
| Shepard, Hovland & Jenkins 1961 I-VI | 3 binary | shape, color, size | background, camera, position |

Value pairs and dimension-to-factor assignment are counterbalanced across simulated participants (as the
originals counterbalanced physical realizations), so no effect rides on one salient factor.

## Learner

Development: EDM-preconditioned U-Net (pixel space, 64x64), trained unconditionally on the development split
with a learned label embedding table whose index 0 = "null" (all development batches use null).

Lab phase (per simulated participant, fresh copy of the developed model): label tokens A, B, (Neither) get
new embeddings. Each trial: (1) draw a fresh photograph of the trial's item; (2) respond with
p(c|x) from the diffusion classifier (below); (3) feedback = k gradient steps on the conditional denoising
loss with the true label (plus the same steps with the null/"lab context" token, see recognition).
Free parameters: learning rate and k (steps per trial), fixed once across ALL experiments (CogSci-26 retuned
alpha per experiment; we do not).

Classification: diffusion classifier (Li et al. 2023; Clark & Jaini 2023):
log p(x|c) ~ -E_{sigma,eps}[ w(sigma) ||D(x+sigma eps; sigma, c) - x||^2 ] (same sigma, eps across classes);
p(c|x) = softmax_c(log pi_c + log p(x|c)). No fitted guessing or temperature.
Band-limited variants (sigma restricted to a low/mid/high band) give the abstraction analysis (C3).

Recognition (old/new, Hayes-Roth): PMI of the photograph with the study context,
log p(x | lab) - log p(x | null), with the "lab" token trained on every study trial. This is the diffusion
counterpart of Cobweb's log-likelihood recognition proxy and of PMI.

## Comparisons and controls

- Cobweb (cobweb-psych code) on the symbolic factor values (the original simulations) and Cobweb continuous on
  the same photographs (same input as the diffusion model).
- GCM (exemplar) and a prototype model on the same pixel space and on DINOv2 features, 2 params each, fitted.
- Discriminative control: the same developed U-Net encoder + linear head trained with cross-entropy on the
  same trials (tests whether the effects need a generative density or come from any learner).
- Removal controls for C3: classify with only high- or only low-noise bands; ideal (closed-form KDE) denoiser
  of the study photographs; no development (from-scratch lab learning).
- Seeds: simulated N = human N (32, 54, 16, ...), report every simulated participant; CIs over participants.

## Order of work

1. Env (dpsych) + MPI3D memmap + stimulus samplers + unit tests (factor mapping, counterbalancing).
2. Development model training (long pole, self-resuming on overcap; ~1 day A40).
3. Medin & Schaffer E1/E2 end to end (diffusion + Cobweb + GCM), figures in the CogSci-26 style.
4. Hayes-Roth (classification + recognition), Smith & Minda (segment curves), SHJ (learning curves).
5. C3 mechanism controls. 6. Phase 2 natural-category basic level. 7. Paper.

## Open issues for the user (see docs/ISSUES.md)
