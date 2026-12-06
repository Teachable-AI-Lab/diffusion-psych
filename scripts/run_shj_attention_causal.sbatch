#!/bin/bash
#SBATCH --partition=tail-lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --exclude=bmo,sky1,sky2,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major,omgwth,sonny,robby,chitti,walle,asimo,eva,ash,calculon,ava,bb8,jarvis,kipp,friday
#SBATCH --output=/nethome/ksingara3/flash/diffusion-psych/logs/shj_attn_%j.out
#SBATCH --error=/nethome/ksingara3/flash/diffusion-psych/logs/shj_attn_%j.err

set -euo pipefail
mkdir -p /nethome/ksingara3/flash/diffusion-psych/logs
cd /nethome/ksingara3/flash/diffusion-psych
echo "Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python -u scripts/run_shj_attention_causal.py
