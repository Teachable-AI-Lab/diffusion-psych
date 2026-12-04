#!/bin/bash
#SBATCH -J dpsych_r15b
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r15b_%j.out
# R15b reported runs, canonical. Usage: sbatch run_r15b.sbatch <alpha>
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
for d in sm98 shj_type1 shj_type2 shj_type3 shj_type4 shj_type5 shj_type6 ms78_exp1 ms78_exp2 hr77; do
  $PY scripts/run_experiment.py --learner basins --backoff --alpha_labels $1 --condition canonical --design $d --tag r15b_a$1 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$d] /"
done
echo R15B_DONE
