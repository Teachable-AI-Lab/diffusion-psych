# Human data (copied verbatim from Teachable-AI-Lab/cobweb-psych, commit b1bea12)

| file | source in cobweb-psych | content |
|---|---|---|
| ms78_exp1_human.csv | central-tendency-effect/results/medin_exp1_anderson_pred.csv | Medin & Schaffer (1978) Exp 1: mean human confidence `Rating` per item; `Prediction` = Anderson's (1991) RMC |
| ms78_exp2_human.csv | central-tendency-effect/results/medin_exp2_observed_and_pred.csv | Medin & Schaffer (1978) Exp 2: `Observed` = proportion correct category, `Rating`, `Errors`; `Prediction` = context model |
| hr77_human.csv | specific-instance-effect/results/classification_ratings.csv | Hayes-Roth & Hayes-Roth (1977): per-code recognition rating and classification rating (negative = Club 1) |
| shj_smith2004_human.csv | linearly-unseparable-categories/human_results_smith.csv | Smith, Minda & Washburn (2004, JEP:G) SHJ types I-VI: percent correct by block |

No human numbers exist as files for the designs added 2026-12-02 (cf82_exp1_correlated, cf82_exp1_uncorrelated,
cf82_exp3, cf82_exp4, gb88): every CSV under cobweb-psych correlated-feature-effect/results and
probability-matching-effect/results is Cobweb model output, not human data, so none is copied. gb88's reference
curve is the analytic P(Rare | symptom) computed from the generating parameters (designs.gluck_bower, extra
"true_p_rare"). base-rate-effect, category-label-feedback-effect, basic-level-advantage and fan-effect results are
also Cobweb output only.

Not available as numbers: Smith & Minda (1998) Exp 2 segment curves (only as a figure in Griffiths et al. 2007).
Do NOT type human values into code; read them from these files. The UTF-8 BOM was stripped from the first line.

Added 2026-12-02 (hv76_*, hc84_*, me88): NO human data files. Provenance check: cobweb-psych
base-rate-effect/results/exp_base_rate_continuous.csv (Homa & Vosburgh 1976) and
category-label-feedback-effect/results/exp_category_label_feedback_continuous.csv (Homa & Cultice 1984) are
Cobweb model output (per-trial `correct` / `accuracy` by seed), and no human CSV exists for either; the Medin &
Edelson (1988) design has no cobweb-psych source. Human reference values must come from the original papers
(../cobweb-psych-src/experiments/*/paper/homa-cultice84.pdf for hc84) and be transcribed from a checked table, never typed from memory.
