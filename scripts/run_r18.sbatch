#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r18_%x_%j.out
# R18 step 2 reported runs. Usage: sbatch -J <name> [--gres=gpu:a40:1] run_r18.sbatch <feat> <design> [<design> ...]
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
F=$1; shift
for d in "$@"; do
  case $d in sm98*) A=2;; hr77) A=1;; ms78*) A=0.1;; cf82_exp4) A=0.2;; cf82*|gb88) A=0.5;; hc84*) A=0.1;; *) A=1;; esac
  $PY scripts/run_experiment.py --learner gausscobweb --feat $F --alpha_labels $A --max_nodes 100 --condition canonical --design $d --tag r18_$F 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$d a=$A] /"
done
echo R18_DONE
