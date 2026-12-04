#!/bin/bash
#SBATCH -J dpsych_cwcont
#SBATCH -p tail-lab
#SBATCH -A tail-lab
#SBATCH --qos=short
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:30:00
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/cwcont_%j.out
# Cobweb's own CONTINUOUS SM98 script (cobweb-psych main, CobwebContinuousTree; the Cobweb variant that 2609.13047 maps
# onto diffusion), run unchanged and with the two settings left commented in the script; P(correct) by block and type.
S=/coc/flash10/ksingara3/diffusion-psych/runs/cobweb_sm98_cont; mkdir -p $S
cd /coc/flash10/ksingara3/cobweb-psych-src && git show main:experiments/prototype-exemplar-transition/exp_smith_minda_continuous.py > $S/base.py
L='        model = CobwebContinuousTree(len(stimuli_tr_shuffled[0]['"'"'features'"'"']), 2, alpha=0.01)'
for v in "asis|alpha=0.01" "pv023|alpha=0.6, prior_var=0.23" "pv06|alpha=0.000001, prior_var=0.6"; do
  n=${v%%|*}; a=${v#*|}; mkdir -p $S/$n
  sed "116s/alpha=0.01)/$a)/" $S/base.py > $S/$n/exp.py; grep -n "CobwebContinuousTree(len" $S/$n/exp.py | grep -v "#"
  cd $S/$n && /coc/flash10/ksingara3/miniconda3/envs/cobweb/bin/python -I exp.py > run.log 2>&1; tail -1 run.log | cut -c1-200
  f=$(ls results/*.csv | head -1)
  echo "== $n"; awk -F, 'NR>1{s=$1; pc=($2=="A")?$6:$7; g=(s==1||s==8)?"P":((s==7||s==14)?"E":"S"); k=g" "$4; sum[k]+=pc; n[k]++} END{for(b=1;b<=10;b++) printf "block %-2d proto %.2f standard %.2f exception %.2f\n", b, sum["P "b]/n["P "b], sum["S "b]/n["S "b], sum["E "b]/n["E "b]}' $f
done
