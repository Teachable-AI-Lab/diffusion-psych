#!/bin/bash
#SBATCH -p overcap
#SBATCH -A overcap
#SBATCH --requeue
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,jill,gideon,nestor,samantha,kitt,xaea-12,voltron,heistotron,cyborg,major
#SBATCH -J dpsych_r12b
#SBATCH -o /coc/flash10/ksingara3/diffusion-psych/slurm/r12b_%j.out
# R12 validation (a) identity with R10 defaults, and the registered ablation (pixel features + glimpse spread).
R=/coc/flash10/ksingara3/diffusion-psych
PY=/coc/flash10/ksingara3/miniconda3/envs/dpsych/bin/python
cd $R
$PY -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 97)" || { echo "no CUDA"; exit 1; }
rm -rf results/shj_type2/modes_canonical_debugident
$PY scripts/run_experiment.py --learner modes --sigma_p 0.9 --condition canonical --design shj_type2 --tag debugident --subjects 0:1 2>&1 | grep -v Warning | tail -1
$PY - <<'PYEOF'
import json
a = json.load(open("results/shj_type2/modes_canonical_main/subj_000.json"))["trials"]
b = json.load(open("results/shj_type2/modes_canonical_debugident/subj_000.json"))["trials"]
same = sum(x.get("choice") == y.get("choice") for x, y in zip(a, b))
print(f"IDENTITY (R10 defaults vs tag main, subject 0): {same}/{len(a)} identical responses (len {len(a)} vs {len(b)})")
PYEOF
F="--feature pixel --bandwidth spread"
[ -f results/calib_sigma_p_r12pix.json ] || $PY scripts/calib_sigma_p.py $F --out results/calib_sigma_p_r12pix.json 2>&1 | grep -v Warning
$PY scripts/taxo_feasibility.py $F --calib results/calib_sigma_p_r12pix.json --out results/taxo_feasibility_r12pix.json 2>&1 | grep -v Warning | grep "==\|GO"
echo R12B_DONE
