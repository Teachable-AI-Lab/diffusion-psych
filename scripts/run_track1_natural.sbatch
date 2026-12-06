#!/bin/bash
#SBATCH -J dpsych_track1
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH --exclude=bmo,sky1,sky2,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major,omgwth,sonny,robby,chitti
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/track1_%j.out
echo "NODE: $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
cd /coc/flash10/ksingara3/diffusion-psych
export TQDM_DISABLE=1
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python scripts/run_track1_natural.py 2>&1 | grep --line-buffered -v Warning
