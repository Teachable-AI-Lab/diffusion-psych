#!/bin/bash
# Login-node waiter (squeue/grep/cp only): when dev training logs step >= 12000, snapshot the checkpoint and submit
# the debug pilot. Capped by timeout by the caller.
R=/coc/flash10/ksingara3/diffusion-psych
cd $R
while true; do
  s=$(grep -ho "^step [0-9]*" slurm/dev_*.out 2>/dev/null | awk '{print $2}' | sort -n | tail -1)
  if [ -n "$s" ] && [ "$s" -ge 12000 ] && [ -f runs/dev/ckpt.pt ]; then
    mkdir -p runs/dev_snap && cp runs/dev/ckpt.pt runs/dev_snap/ckpt.pt.tmp && mv runs/dev_snap/ckpt.pt.tmp runs/dev_snap/ckpt.pt
    echo "snapshot at logged step $s"; sbatch scripts/debug_snapshot.sbatch; exit 0
  fi
  sleep 120
done
