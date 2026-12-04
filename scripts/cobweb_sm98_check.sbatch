#!/bin/bash
#SBATCH -J dpsych_cwchk
#SBATCH -p tail-lab
#SBATCH -A tail-lab
#SBATCH --qos=short
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/cwchk_%j.out
# Runs Cobweb's own SM98 script (cobweb-psych main, Rational Account settings alpha=2, max_nodes=100) in a scratch copy,
# then prints P(correct) per block by item type, to confirm the reference phase change R16 ports.
S=/coc/flash10/ksingara3/diffusion-psych/runs/cobweb_sm98_check; mkdir -p $S/results
cd /coc/flash10/ksingara3/cobweb-psych-src && git show main:experiments/prototype-exemplar-transition/exp_smith_minda.py > $S/exp_smith_minda.py
cd $S && /coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python -I exp_smith_minda.py > run.log 2>&1; tail -2 run.log
awk -F, 'NR>1{s=$1; pc=($2=="A")?$6:$7; g=(s==1||s==8)?"P":((s==7||s==14)?"E":"S"); k=g" "$4; sum[k]+=pc; n[k]++} END{for(b=1;b<=10;b++) printf "block %-2d proto %.2f standard %.2f exception %.2f\n", b, sum["P "b]/n["P "b], sum["S "b]/n["S "b], sum["E "b]/n["E "b]}' results/exp_smith-minda.csv
