#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -J dpsych_r12a
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r12a_%j.out
# R12 validation (registry R12 b-e), primary learner: bottleneck features + glimpse-spread bandwidth. Non-reported tasks.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)" || { echo "no CUDA"; exit 1; }
F="--feature bottleneck --bandwidth spread"
[ -f results/calib_sigma_p_r12.json ] || $PY scripts/calib_sigma_p.py $F --out results/calib_sigma_p_r12.json 2>&1 | grep -v Warning
SP=$($PY -c "import json;v=json.load(open('results/calib_sigma_p_r12.json'))['sigma_p'];print(v if v else 'NONE')")
[ "$SP" = NONE ] && { echo "R12 (b): no sigma_p passes calibration; stopping"; exit 1; }
echo "R12 sigma_p = $SP"
$PY scripts/taxo_feasibility.py $F --calib results/calib_sigma_p_r12.json --out results/taxo_feasibility_r12.json 2>&1 | grep -v Warning | grep "==\|GO"
$PY scripts/diag_structure.py --calib results/calib_sigma_p_r12.json --out results/diag_structure_r12.json 2>&1 | grep -v Warning
for f in color shape size horizontal vertical; do for c in canonical varied; do
  $PY scripts/run_experiment.py --learner modes $F --sigma_p $SP --condition $c --design rule1d_$f --tag r12check --subjects 0:4 2>&1 | grep -v Warning | tail -1 | sed "s/^/[$f $c] /"
done; done
echo R12A_DONE
