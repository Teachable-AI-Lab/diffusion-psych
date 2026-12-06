# diffusion-psych (CogSci 2027)

**Diffusion Models as End-to-End Proxies for Human Categorization at Naturalistic Scale**

Evaluates a single label-free Representation Diffusion Model (**RCG**: frozen self-supervised MoCo-v3 ViT-B + unconditional 56M `SimpleMLP` denoiser pretrained on 1.28M unlabeled ImageNet photos) across a two-track naturalistic benchmark, side by side with **Continuous Cobweb**, **GCM**, **Prototype**, and **Discriminative MLP**:

- **Track 1 — Emergent Natural Categories (Zero Labels):** Basic-level Category Utility & Corter–Gluck advantage (Rosch 1976; Corter & Gluck 1992), direct Cobweb depth ↔ RCG noise alignment (`ρ = -0.93`, peak `ARI = 0.610`), typicality gradients (Rosch 1975), atypical entry-level shift (Jolicoeur et al. 1984), Rosch–Macé reconciliation (Macé et al. 2009), and 3-seed unlabeled perceptual expertise (Tanaka & Taylor 1991).
- **Track 2 — Trial-by-Trial Varied-Photograph Learning (One Fixed Learner):** Never-repeated ImageNet and CelebA-6 real human photographs on every study/test trial across SM98 (prototype-to-exemplar wave + dynamic score-ascent mode reorganization), HR77 (PMI frequency dissociation), HV76 (size × distortion transfer), MS78 Exp. 2 (out-of-domain CelebA faces, `r = 0.991` with Cobweb), SHJ Types I/II/IV/VI (plus ALCOVE separable-vs.-integral selective-attention control), and minimalism ablations (`LoRA r=2`, 0-param `Direct-FT`, 256-d `Emb-Only`).

## Environment

- Python/PyTorch env: `/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python` (run heavy GPU jobs on SLURM compute nodes only).
- LaTeX build env: `/coc/flash10/ksingara3/miniconda3/envs/tex/bin/tectonic`.

## Reproducing the CogSci 2027 Results & Paper

```bash
# Track 1: Zero-shot natural-category suite + Cobweb depth-vs-noise bridge & 3-seed expertise
sbatch scripts/run_track1_natural.sbatch
sbatch scripts/run_track1_cobweb_bridge.sbatch

# Track 2: Varied ImageNet (SM98, HR77, HV76) & CelebA-6 (MS78, SHJ) + uniform x0_norm ablations
sbatch scripts/run_track2_imagenet.sbatch
sbatch scripts/run_track2_celeba.sbatch
sbatch scripts/run_track2_step1.sbatch

# Causal ALCOVE separable-vs.-integral SHJ control
sbatch scripts/run_shj_attention_causal.sbatch

# Regenerate all 7 publication figures (figures/cogsci27_e2e/ -> paper/cogsci27/figures/)
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python scripts/make_stimuli_and_arch_figures.py
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python scripts/plot_cogsci27_figures.py
cp figures/cogsci27_e2e/*.pdf paper/cogsci27/figures/

# Compile 6-page CogSci 2027 manuscript
cd paper/cogsci27 && /coc/flash10/ksingara3/miniconda3/envs/tex/bin/tectonic -X compile main.tex
```

## Key Files

- `dpsych/rdm_learner.py` — End-to-End Representation Diffusion learner (`LoRA`, `Direct-FT`, `Emb-Only`, Tweedie `x0_norm` readout, PMI, dynamic mode extraction).
- `dpsych/gausscobweb.py` — Continuous Cobweb reference implementation.
- `docs/E2E_REDESIGN_SUMMARY.md` — Design rationale and complete experimental summary.
- `paper/cogsci27/main.tex` & `paper/cogsci27/main.pdf` — Compiled CogSci 2027 manuscript (6 body pages + 2 reference pages).
