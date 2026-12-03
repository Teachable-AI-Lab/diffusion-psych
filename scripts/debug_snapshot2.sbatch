#!/bin/bash
#SBATCH -J dpsych_dbg2
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/dbg_%j.out
# DEBUG pilot on an early development snapshot (NOT the registered calibration; rule1d only, no reported design):
# does lab learning work at all, how saturated are responses, how do object vs scene factors compare.
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
CK=runs/dev_snap/ckpt.pt
for cfg in ${CFGS:-all:1e-2:4 all:1e-1:4 emb:1:4 emb:10:4}; do
  IFS=: read params lr k <<< "$cfg"
  for f in background size; do
    $PY scripts/run_experiment.py --design rule1d_$f --ckpt $CK --subjects 0:2 --max_runs 6 --n_test_photos 8 \
      --params $params --lr $lr --k $k --tag debugsnap_${params}_lr${lr}_k${k} 2>&1 | tail -2
  done
done
echo DBG_DONE
