#!/bin/bash
#SBATCH -J dpsych_t2_in
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:1
#SBATCH --exclude=bmo,sky1,sky2,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major,omgwth,sonny,robby,chitti,walle,asimo,eva,ash,calculon,ava,bb8,jarvis,kipp
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/t2_in_%j.out
echo "NODE: $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
cd /coc/flash10/ksingara3/diffusion-psych
export TQDM_DISABLE=1
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python -u scripts/run_track2_imagenet.py 2>&1 | grep --line-buffered -v Warning
