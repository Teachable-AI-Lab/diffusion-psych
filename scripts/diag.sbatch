#!/bin/bash
#SBATCH -J dpsych_diag
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/diag_%j.out
# Usage: sbatch scripts/diag.sbatch <script.py> [args]  (diagnostics only; never a reported run)
cd /coc/flash10/ksingara3/diffusion-psych
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python scripts/"$@" 2>&1 | grep --line-buffered -v Warning
