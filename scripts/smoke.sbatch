#!/bin/bash
#SBATCH -J dpsych_smoke
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/smoke_%j.out
# Tests + 200-step development smoke + one simulated participant per design (short), + cobweb env check.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
$PY -m pytest -q tests 2>&1 | tail -5
rm -rf runs/smoke results/*/smoke
$PY scripts/train_dev.py --smoke --out runs/smoke 2>&1 | tail -4
for d in ms78_exp1 hr77 sm98 shj_type2 rule1d_size; do
  $PY scripts/run_experiment.py --design $d --ckpt runs/smoke/ckpt.pt --tag smoke --subjects 0:1 --max_runs 2 --n_test_photos 4 2>&1 | tail -3
done
/coc/flash10/ksingara3/miniconda3/envs/cobweb/bin/python -c "from cobweb.cobweb_discrete import CobwebDiscreteTree; from cobweb.cobweb_continuous import CobwebContinuousTree; print('cobweb env OK')"
CPY=/coc/flash10/ksingara3/miniconda3/envs/cobweb/bin/python
for l in gcm prototype cobweb_photo; do
  $CPY scripts/run_experiment.py --design ms78_exp1 --learner $l --tag smoke --subjects 0:1 --max_runs 3 2>&1 | tail -2
done
