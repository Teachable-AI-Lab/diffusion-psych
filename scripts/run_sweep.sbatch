#!/bin/bash
#SBATCH -J dpsych_sweep
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/sweep_%j.out
# Registry R14 sweep. Usage: sbatch run_sweep.sbatch <alpha> <mmse|spread>. Resumable; resubmits until SWEEP_DONE.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
A=$1; BW=$2
if [ "$BW" = mmse ]; then SP=0.9; F="--feature pixel --bandwidth mmse"; else SP=0.556; F="--feature pixel --bandwidth spread"; fi
START=$(date +%s)
for d in sm98 ms78_exp1 ms78_exp2 hr77; do
  if [ $(( $(date +%s) - START )) -gt 12600 ]; then sbatch $R/scripts/run_sweep.sbatch "$A" "$BW"; exit 0; fi
  $PY scripts/run_experiment.py --learner modes $F --sigma_p $SP --alpha_labels $A --condition canonical --design $d --tag sweep_a${A}_${BW} 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$A $BW $d] /"
done
echo SWEEP_DONE
