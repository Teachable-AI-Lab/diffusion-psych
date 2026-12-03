# Paper figures (CogSci 2027): layout plan

User 2026-12-03: the main text replicates the original studies' figures, structured like the Rational Account paper
(MacLellan et al., CogSci-26, arXiv 2603.29895, papers/2603.29895.txt); extracted hierarchies go to the appendix
(at most one in the main text).

Each main-text section follows Rational Account: **Human Study Design**, **Simulation Methodology**, **Results and
Discussion**, and one figure built like the original. Model = the diffusion learner (canonical condition, the
faithful replication); comparison learners only where the original paper compared models.

| Section | Original figure to mirror | Our figure | Human / comparator numbers |
|---|---|---|---|
| Central tendencies (Hayes-Roth & Hayes-Roth 1977) | Rational Account Fig. 1 + 2 | (a) P(Club 1) and (b) recognition log-likelihood, **aggregated by item type** (Prototype, 1-transform high/low frequency, 2-transform, Either, Neither), types ordered by mean human rating, 95% CI, Spearman rho in the legend | data_human/hr77_human.csv |
| Exemplar effects, non-linearly separable (Medin & Schaffer 1978 exp 1 and 2) | Rational Account Fig. 3 + 4 | P(A) per item, items ordered by human Category A confidence; circles = training, triangles = novel; fill A white / B black; lines connect items of the same category and type; comparator series = Anderson's RMC (exp 1) and the context model (exp 2) as published | data_human/ms78_exp1_human.csv (Rating, Prediction = RMC), ms78_exp2_human.csv (Observed, Rating, Prediction = context model) |
| Prototype-to-exemplar transition (Smith & Minda 1998 exp 2, NLS) | Rational Account Fig. 5 (Griffiths et al. 2007 Fig.) | per-item P(A) across segments: one line per stimulus, A white, B black, exceptions triangles; human panel only as a cited reproduction (numbers not available) | none as numbers |
| Category structure difficulty (Shepard, Hovland & Jenkins 1961) | Nosofsky et al. 1994 / Smith et al. 2004 learning curves | proportion correct (or errors) by block for types I-VI, human and model as two panels with the same axes | data_human/shj_smith2004_human.csv |
| Distortion / prototype effects (Homa & Vosburgh 1976; Homa & Cultice 1984) | original papers' accuracy-by-distortion-level plots | accuracy for old / new low / medium / high distortions and prototype, by category size and feedback condition | none as files (transcribe from tables only if checked) |
| Basic level on everyday objects (Rosch et al. 1976 style) | 2609.13047 Fig. 2 + 3 | distinctiveness curve over noise level with the peak marked, and the basic-level prototypes of the core classes; ARI of the extracted taxonomy with sup / basic / sub by noise level | ImageNet labels (WordNet / Rosch levels) |

Appendix: merge-path hierarchies (2609.13047 Fig. 1 style) for the taxonomy and for MPI3D; varied-condition
results; comparison learners on every design; R10 vs R13 learner ablation.

Rules: every figure states its data source; human and model share axes; no overlapping text; captions self-contained.
