#!/bin/bash
#SBATCH -J dpsych_r15v
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r15v_%j.out
# R15 validation on the calibration task (rule1d, canonical, 4 participants per object factor).
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
for f in color shape size horizontal vertical; do
  $PY scripts/run_experiment.py --learner basins --condition canonical --design rule1d_$f --tag r15check --subjects 0:4 2>&1 | grep -v Warning | grep "subject\|Error\|Trace" | sed "s/^/[$f] /"
done
echo R15V_DONE
