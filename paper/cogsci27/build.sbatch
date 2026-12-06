#!/bin/bash
#SBATCH -J dpsych_tex
#SBATCH -p tail-lab
#SBATCH -A tail-lab
#SBATCH --qos=short
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/tex_%j.out
# Build the CogSci-27 draft with tectonic (biblatex/biber handled by tectonic).
cd /coc/flash10/ksingara3/diffusion-psych/paper/cogsci27
cp ../../figures/cogsci27_final/*.pdf figures/ 2>/dev/null
/coc/flash10/ksingara3/miniconda3/envs/tex/bin/tectonic -X compile main.tex 2>&1 | tail -40
ls -la main.pdf
