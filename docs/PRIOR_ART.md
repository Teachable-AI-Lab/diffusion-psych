# Prior art (web check 2026-12-02; snippet-level for some entries, verify before citing)

Closest (must cite and differentiate):
- Wang, Singaravadivelan & MacLellan, arXiv 2609.13047. Diffusion and Cobweb correspondence; basic level at an
  intermediate noise level; MNIST and Fashion-MNIST only; no human data.
- Jaini, Clark & Geirhos, ICLR 2024, "Intriguing Properties of Generative Classifiers" (arXiv 2309.16779).
  Shape bias and error consistency against humans; no learning, typicality, prototype/exemplar or basic-level data.
  Method: Li et al. ICCV 2023 (arXiv 2303.16203); Clark & Jaini 2023 (arXiv 2303.15233).
- Tartaglini, Vong & Lake, CogSci 2021. SHJ 1961 from pixels with a CNN and ALCOVE; no diffusion model.
- Battleday, Peterson & Griffiths, Nature Communications 2020 (arXiv 1904.12690). Prototype and exemplar models
  in deep feature spaces on CIFAR-10H.

Theory links:
- Memorization and generalization in diffusion: Halder et al. arXiv 2411.17807 (Gaussian-kernel model of the
  transition); arXiv 2505.16959 (generalization arrives before memorization in training); arXiv 2606.14390
  (local coverage governs memorization). None cite GCM or prototype theory.
- Class commitment over noise: Biroli et al. Nat. Comm. 2024 (arXiv 2402.18491, speciation); Sclocchi, Favero &
  Wyart PNAS 2025 (arXiv 2402.16991); Achilli et al. arXiv 2602.04404 (successive speciation for finer classes).

Human data on naturalistic images: CIFAR-10H (public); THINGS norms (OSF); Nosofsky rocks (osf.io/w64fv,
unverified). No photographic human replications of MS78, HR77, SM98 or SHJ found.

Unverified title only: arXiv 2608.22154 "More accurate behavioral predictions with hybrid Bayesian-connectionist
models".
