#!/bin/bash
#SBATCH -J dpsych_dev
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/dev_%j.out
# Development training, self-resuming. Exit 3 = time budget reached -> resubmit; 97 = no GPU -> resubmit.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)"; pre=$?
if [ $pre -ne 0 ]; then echo "preflight: no CUDA on $(hostname)"; sbatch --exclude=$(hostname),sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major $R/scripts/train_dev.sbatch "$@"; exit 0; fi
nvidia-smi --query-gpu=name,memory.used --format=csv
$PY scripts/train_dev.py "$@" --steps 60000; rc=$?
echo "exit $rc"
if [ $rc -eq 3 ] || [ $rc -eq 97 ]; then sbatch $R/scripts/train_dev.sbatch "$@"; fi
