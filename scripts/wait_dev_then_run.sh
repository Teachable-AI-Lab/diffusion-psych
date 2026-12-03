#!/bin/bash
# Login-node waiter (file test + sbatch only): submit the reported runs once development training has finished.
cd /coc/flash10/ksingara3/diffusion-psych
while [ ! -f runs/dev/FINISHED ]; do sleep 300; done
sbatch scripts/run_all.sbatch
