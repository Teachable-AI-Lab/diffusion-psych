#!/bin/bash
#SBATCH -J dpsych_r17
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r17_%j.out
# R17 (SM98 split-position stimuli, R16b learner) reported runs, canonical. Usage: sbatch run_r17.sbatch <alpha> <design> [<design> ...] (alpha = Cobweb paper value)
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
A=$1; shift; for d in "$@"; do
  $PY scripts/run_experiment.py --learner basins --cobweb --dedupe --max_nodes 100 --alpha_labels $A --condition canonical --design $d --tag r17_a$A 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$d] /"
done
echo R17_DONE
