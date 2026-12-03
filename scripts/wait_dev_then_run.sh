#!/bin/bash
# Login-node waiter (file tests + squeue + sbatch only). Usage: wait_dev_then_run.sh [jobid ...]
# 1) development model finished -> reported runs (run_all.sbatch also writes the registered sigma_p);
# 2) taxonomy model finished AND registered sigma_p exists -> T1 feasibility readout.
# Exits after any submission or when a watched job id leaves the queue (the caller re-arms it).
cd /coc/flash10/ksingara3/diffusion-psych
while true; do
  if [ ! -f slurm/.run_all_submitted ] && [ -f runs/dev/FINISHED ]; then
    sbatch scripts/run_all.sbatch && touch slurm/.run_all_submitted; echo "EVENT run_all submitted"; exit 0; fi
  if [ ! -f slurm/.taxofeas_submitted ] && [ -f runs/taxo_dev/FINISHED ] && [ -f results/calib_sigma_p.json ]; then
    sbatch scripts/taxo_feasibility.sbatch && touch slurm/.taxofeas_submitted; echo "EVENT taxofeas submitted"; exit 0; fi
  for j in "$@"; do
    squeue -h -j $j 2>/dev/null | grep -q . || { echo "EVENT job $j left the queue"; exit 0; }
  done
  sleep 120
done
