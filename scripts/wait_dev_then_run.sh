#!/bin/bash
# Login-node waiter (file tests + sbatch only).
# 1) development model finished -> reported runs (run_all.sbatch also writes the registered sigma_p);
# 2) taxonomy model finished AND registered sigma_p exists -> T1 feasibility readout.
cd /coc/flash10/ksingara3/diffusion-psych
A=0; T=0
[ -f slurm/.run_all_submitted ] && A=1
[ -f slurm/.taxofeas_submitted ] && T=1
while [ $A = 0 ] || [ $T = 0 ]; do
  if [ $A = 0 ] && [ -f runs/dev/FINISHED ]; then sbatch scripts/run_all.sbatch && touch slurm/.run_all_submitted; A=1; fi
  if [ $T = 0 ] && [ -f runs/taxo_dev/FINISHED ] && [ -f results/calib_sigma_p.json ]; then
    sbatch scripts/taxo_feasibility.sbatch && touch slurm/.taxofeas_submitted; T=1; fi
  [ $A = 1 ] && [ $T = 1 ] && break
  sleep 300
done
echo "waiter done"
