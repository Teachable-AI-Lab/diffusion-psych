#!/bin/bash
#SBATCH -J dpsych_base
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/base_%j.out
# Reported comparison-learner runs (registry R11): spec chosen once on rule1d (scripts/calib_baselines.py),
# CobwebPhoto alpha 0.01 fixed. Same designs, order, conditions and procedures as scripts/run_all.sbatch.
# CPU only. Resumable (finished participants skipped); resubmits itself until BASELINES_DONE.
R=/coc/flash10/ksingara3/diffusion-psych
CPY=/coc/flash10/ksingara3/miniconda3/envs/cobweb/bin/python
cd $R
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
[ -f results/calib_baselines.json ] || $CPY scripts/calib_baselines.py 2>&1 | grep -v Warning
SPEC=$($CPY -c "import json;v=json.load(open('results/calib_baselines.json'))['spec'];print(v if v else 'NONE')")
[ "$SPEC" = NONE ] && { echo "R11: no spec passes calibration; stopping"; exit 1; }
echo "spec = $SPEC"
START=$(date +%s)
DESIGNS="shj_type2 shj_type4 ms78_exp1 ms78_exp2 hr77 sm98 shj_type1 shj_type3 shj_type5 shj_type6 cf82_exp1_correlated cf82_exp1_uncorrelated cf82_exp3 cf82_exp4 gb88 hv76_uniform_low hv76_mixed hc84_feedback_low hc84_feedback_medium hc84_feedback_high hc84_feedback_mixed hc84_nofeedback_low hc84_nofeedback_medium hc84_nofeedback_high hc84_nofeedback_mixed me88"
run_learner() {
  for cond in canonical varied; do
    for d in $DESIGNS; do
      [ $(( $(date +%s) - START )) -gt 12600 ] && return 3
      $CPY scripts/run_experiment.py --learner $1 --spec $SPEC --alpha 0.01 --condition $cond --design $d --tag main 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$1 $cond $d] /"
    done
  done
}
run_learner gcm & P1=$!
run_learner prototype & P2=$!
run_learner cobweb_photo & P3=$!
wait $P1; A=$?; wait $P2; B=$?; wait $P3; C=$?
if [ $A = 3 ] || [ $B = 3 ] || [ $C = 3 ]; then echo "time budget; resubmitting"; sbatch $R/scripts/run_baselines.sbatch; exit 0; fi
echo BASELINES_DONE
