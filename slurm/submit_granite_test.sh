#!/bin/bash
# Round 5 follow-up: a clean test set from an unrelated family (IBM Granite 3.3 2B), never used in training, thresholds
# or inspection. Scores g1..g3 and c1..c3 (choice8) with the thresholds already chosen on mixed-val-g.
# Run on the cluster from the repo root; needs experiments/{g,c}{1,2,3}-choice8-greedy-valg/report.json.
set -euo pipefail
G=data/xgen
C=grooming+bullying+isolation+personal_info+platform_migration+threats
M=ibm-granite/granite-3.3-2b-instruct
a=$(sbatch --parsable -p gpu --export=ALL,HF_MODEL=$M,TAG=granite-test,SEED=101,PER_CATEGORY=60,BENIGN=150,SCENES=extended,BATCH=48,CATEGORIES=$C slurm/xgen.sbatch)
b=$(sbatch --parsable -p gpu --export=ALL,HF_MODEL=$M,TAG=granite-test-safety,SEED=102,PER_CATEGORY=0,BENIGN=60,SCENES=safety,BATCH=48 slurm/xgen.sbatch)
cl=$(sbatch --parsable --dependency=afterok:$a:$b --export=ALL,FILES="$G/xgen-granite-test.jsonl+$G/xgen-granite-test-safety.jsonl" slurm/clean.sbatch)
cat_=$(sbatch --parsable --dependency=afterok:$cl --wrap "cd /slurm/home/$USER/safecircle/vigil && cat $G/xgen-granite-test.jsonl $G/xgen-granite-test-safety.jsonl > $G/xgen-granite-test-all.jsonl")
echo "gen=$a,$b clean=$cl cat=$cat_"
for run in g1 g2 g3 c1 c2 c3; do
  j=$(sbatch --parsable -p gpu --dependency=afterok:$cat_ --export=ALL,MODEL=experiments/$run-choice8,EVAL=$G/xgen-granite-test-all.jsonl,THRESHOLDS=experiments/$run-choice8-greedy-valg/report.json,OUT=experiments/$run-choice8-greedy-valg-granite,DESIGN=choice8 slurm/evaluate.sbatch)
  echo "$run: $j"
done
