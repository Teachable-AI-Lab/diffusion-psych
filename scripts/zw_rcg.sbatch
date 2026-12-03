#!/bin/bash
#SBATCH -J dpsych_rcg
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/zwrcg_%j.out
# Usage: sbatch scripts/diag.sbatch <script.py> [args]  (diagnostics only; never a reported run)
cd /coc/flash10/ksingara3/diffusion-psych; export TQDM_DISABLE=1
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python -m pip install --quiet timm einops 2>&1 | tail -2  # user-approved 2026-12-03
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python scripts/"$@" 2>&1 | grep --line-buffered -v Warning
