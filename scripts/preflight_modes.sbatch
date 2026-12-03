#!/bin/bash
#SBATCH -J dpsych_pre
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/pre_%j.out
# Crash test only (not a reported run): every design x condition with the modes learner on the current
# (unfinished) development checkpoint, 1 participant, 2 runs, 8 test photos. Outputs tagged debugpre.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
cp runs/dev/ckpt.pt /tmp/pre_ckpt_$SLURM_JOB_ID.pt
DESIGNS="shj_type2 shj_type4 ms78_exp1 ms78_exp2 hr77 sm98 shj_type1 shj_type3 shj_type5 shj_type6 cf82_exp1_correlated cf82_exp1_uncorrelated cf82_exp3 cf82_exp4 gb88 hv76_uniform_low hv76_mixed hc84_feedback_low hc84_feedback_medium hc84_feedback_high hc84_feedback_mixed hc84_nofeedback_low hc84_nofeedback_medium hc84_nofeedback_high hc84_nofeedback_mixed me88"
for cond in canonical varied; do for d in $DESIGNS; do
  OUT=$($PY scripts/run_experiment.py --learner modes --sigma_p 0.556 --ckpt /tmp/pre_ckpt_$SLURM_JOB_ID.pt --condition $cond --design $d --tag debugpre --subjects 0:1 --max_runs 2 --n_test_photos 8 2>&1 | grep -v Warning)
  if echo "$OUT" | grep -q "Traceback"; then echo "FAIL $cond $d"; echo "$OUT" | tail -8; else echo "ok $cond $d: $(echo "$OUT" | tail -1)"; fi
done; done
rm -f /tmp/pre_ckpt_$SLURM_JOB_ID.pt
echo PREFLIGHT_DONE
