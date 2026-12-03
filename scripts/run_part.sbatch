#!/bin/bash
#SBATCH -J dpsych_part
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/part_%j.out
# Same reported runs as run_all.sbatch (same learner, settings, tag), for a slice of designs, to parallelise.
# Usage: sbatch run_part.sbatch <condition> "<design ...>". Resumable; resubmits itself until PART_DONE.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
COND=$1; DESIGNS=$2
[ -f results/calib_sigma_p.json ] || { echo "no registered sigma_p"; exit 1; }
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)" || { echo "no CUDA on $(hostname)"; sbatch --exclude=$(hostname),sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major $R/scripts/run_part.sbatch "$COND" "$DESIGNS"; exit 0; }
SP=$($PY -c "import json;print(json.load(open('results/calib_sigma_p.json'))['sigma_p'])")
echo "sigma_p = $SP; $COND: $DESIGNS"
START=$(date +%s)
for d in $DESIGNS; do
  if [ $(( $(date +%s) - START )) -gt 12600 ]; then echo "time budget; resubmitting"; sbatch $R/scripts/run_part.sbatch "$COND" "$DESIGNS"; exit 0; fi
  $PY scripts/run_experiment.py --learner modes --sigma_p $SP --condition $COND --design $d --tag main 2>&1 | grep -v Warning | tail -2
done
echo PART_DONE
