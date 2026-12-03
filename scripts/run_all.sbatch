#!/bin/bash
#SBATCH -J dpsych_all
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/all_%j.out
# Reported runs with the final development model (registry R1, R5-R7). Order: SHJ II and IV first, then the rest.
# Resumable (finished participants are skipped); resubmits itself until RUN_ALL_DONE.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
[ -f runs/dev/FINISHED ] || { echo "development model not finished"; exit 1; }
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)" || { echo "no CUDA on $(hostname)"; sbatch --exclude=$(hostname),sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major $R/scripts/run_all.sbatch; exit 0; }
[ -f results/calib_sigma_p.json ] || $PY scripts/calib_sigma_p.py 2>&1 | grep -v Warning
SP=$($PY -c "import json;v=json.load(open('results/calib_sigma_p.json'))['sigma_p'];print(v if v else 'NONE')")
[ "$SP" = NONE ] && { echo "R8: no sigma_p passes calibration; stopping"; exit 1; }
echo "sigma_p = $SP"
START=$(date +%s)
DESIGNS="shj_type2 shj_type4 ms78_exp1 ms78_exp2 hr77 sm98 shj_type1 shj_type3 shj_type5 shj_type6 cf82_exp1_correlated cf82_exp1_uncorrelated cf82_exp3 cf82_exp4 gb88 hv76_uniform_low hv76_mixed hc84_feedback_low hc84_feedback_medium hc84_feedback_high hc84_feedback_mixed hc84_nofeedback_low hc84_nofeedback_medium hc84_nofeedback_high hc84_nofeedback_mixed me88"
for cond in canonical varied; do
  for d in $DESIGNS; do
    if [ $(( $(date +%s) - START )) -gt 12600 ]; then echo "time budget; resubmitting"; sbatch $R/scripts/run_all.sbatch; exit 0; fi
    $PY scripts/run_experiment.py --learner modes --sigma_p $SP --condition $cond --design $d --tag main 2>&1 | grep -v Warning | tail -2
  done
done
echo RUN_ALL_DONE
