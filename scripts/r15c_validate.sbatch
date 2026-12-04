#!/bin/bash
#SBATCH -J dpsych_r15cv
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r15cv_%j.out
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
for a in 0.556 0.9 1.456; do for f in color shape size horizontal vertical; do
  $PY scripts/run_experiment.py --learner basins --sigma_m $a --condition canonical --design rule1d_$f --tag r15ccheck_sm$a --subjects 0:4 2>&1 | grep -v Warning | grep "subject\|Error\|Trace" | sed "s/^/[$a $f] /"
done; done
echo R15CV_DONE
