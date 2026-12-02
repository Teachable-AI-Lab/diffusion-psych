#!/bin/bash
#SBATCH -J dpsych_cal
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/cal_%j.out
# Calibration of the lab learner's free parameters on rule1d (object factors only), ONCE, before any reported
# design is run. Registered selection rule (docs/REGISTRY.md): a setting passes if accuracy in blocks 3-4 (trials
# 17-32) is >= 90% on the median object factor (median over the 5 factors of the mean over 4 participants). Among
# passing settings prefer params=emb (the developed perceptual system stays frozen; a concept = a token), then the
# smallest lr*k. If none passes, stop and report (no exceptions).
# Resumable: run_experiment skips finished participants.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)" || { echo "no CUDA on $(hostname)"; exit 1; }
for cfg in all:3e-4 all:1e-3 all:3e-3 emb:1e-2 emb:3e-2 emb:1e-1; do
  params=${cfg%%:*}; lr=${cfg##*:}
  for k in 2 4; do
    for f in color shape size horizontal vertical; do
      $PY scripts/run_experiment.py --design rule1d_$f --subjects 0:4 --max_runs 8 --n_test_photos 4 \
        --params $params --lr $lr --k $k --tag cal_${params}_lr${lr}_k${k} 2>&1 | tail -1
    done
  done
done
echo CAL_DONE
