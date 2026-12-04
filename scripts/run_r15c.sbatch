#!/bin/bash
#SBATCH -J dpsych_r15c
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r15c_%j.out
# R15c reported runs, canonical. Usage: sbatch run_r15c.sbatch <sigma_m>
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
for d in sm98 shj_type1 shj_type2 shj_type3 shj_type4 shj_type5 shj_type6 ms78_exp1 ms78_exp2 hr77; do
  $PY scripts/run_experiment.py --learner basins --sigma_m $1 --condition canonical --design $d --tag r15c_sm$1 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$d] /"
done
echo R15C_DONE
