#!/bin/bash
#SBATCH -J dpsych_an
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/an_%j.out
# Usage: sbatch scripts/analyze.sbatch [args for analyze.py]
cd /coc/flash10/ksingara3/diffusion-psych
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python scripts/analyze.py "$@" 2>&1 | grep -v Warning
