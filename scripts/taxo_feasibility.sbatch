#!/bin/bash
#SBATCH -J dpsych_taxofeas
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/taxofeas_%j.out
# Registry T1 readout: needs runs/taxo_dev/FINISHED and the registered sigma_p (results/calib_sigma_p.json).
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
[ -f runs/taxo_dev/FINISHED ] && [ -f results/calib_sigma_p.json ] || { echo "prerequisites missing"; exit 1; }
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)" || { echo "no CUDA on $(hostname)"; sbatch --exclude=$(hostname),sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major $R/scripts/taxo_feasibility.sbatch; exit 0; }
$PY scripts/taxo_feasibility.py 2>&1 | grep -v Warning
