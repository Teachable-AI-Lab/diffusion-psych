#!/bin/bash
#SBATCH -J dpsych_swsp
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/swsp_%j.out
# Registry R14b. Usage: sbatch run_sweep_sp.sbatch <sigma_p>
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
for d in sm98 ms78_exp1; do
  $PY scripts/run_experiment.py --learner modes --sigma_p $1 --condition canonical --design $d --tag sweep_sp$1 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$1 $d] /"
done
echo SWEEP_DONE
