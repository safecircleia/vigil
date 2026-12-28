#!/bin/bash
# Round 5: more generator FAMILIES in training. Adds Phi-3.5, SmolLM3 and OLMo-2 (risky + benign chats) to the
# round-4/banter training items (mix6), then trains choice8 for three seeds (runs g1..g3).
# Phi and SmolLM3 were validation generators before, so thresholds now come from generators that are still unseen:
# Mistral/Gemma-2 val + Falcon3 + Llama-3.2-3B (never in training). Final clean test: Gemma-4-E2B (never inspected).
# The old c1..c3 models are rescored on the same new validation/test files for a like-for-like comparison.
# Run on the cluster from the repo root. choice8 only (the design exported for mobile).
set -euo pipefail
G=data/xgen
C=grooming+bullying+isolation+personal_info+platform_migration+threats
gen() { # tag model seed per_category benign scenes batch [categories]
  sbatch --parsable -p gpu --export=ALL,HF_MODEL=$2,TAG=$1,SEED=$3,PER_CATEGORY=$4,BENIGN=$5,SCENES=$6,BATCH=$7${8:+,CATEGORIES=$8} slurm/xgen.sbatch
}
declare -A J
J[phi]=$(gen phi-train microsoft/Phi-3.5-mini-instruct 91 300 900 basic 48 $C)
J[phis]=$(gen phi-safety2 microsoft/Phi-3.5-mini-instruct 92 0 600 safety 48)
J[smol]=$(gen smol-train HuggingFaceTB/SmolLM3-3B 93 300 900 basic 48 $C)
J[smols]=$(gen smol-safety2 HuggingFaceTB/SmolLM3-3B 94 0 600 safety 48)
J[olmo]=$(gen olmo-train allenai/OLMo-2-1124-7B-Instruct 95 300 900 basic 32 $C)
J[olmos]=$(gen olmo-safety allenai/OLMo-2-1124-7B-Instruct 96 0 600 safety 32)
J[l32v]=$(gen l32-val meta-llama/Llama-3.2-3B-Instruct 97 50 150 extended 48 $C)
J[l32vs]=$(gen l32-val-safety meta-llama/Llama-3.2-3B-Instruct 98 0 60 safety 48)
J[g4t]=$(gen g4-test google/gemma-4-E2B-it 99 60 150 extended 32 $C)
J[g4ts]=$(gen g4-test-safety google/gemma-4-E2B-it 100 0 60 safety 32)
echo "generation: ${J[*]}"
deps=$(IFS=:; echo "${J[*]}")
TRAINSET="$G/xgen-phi-train.jsonl+$G/xgen-phi-safety2.jsonl+$G/xgen-smol-train.jsonl+$G/xgen-smol-safety2.jsonl+$G/xgen-olmo-train.jsonl+$G/xgen-olmo-safety.jsonl"
VALSET="$G/xgen-mistral-val.jsonl+$G/xgen-gemma-val.jsonl+$G/xgen-falcon-val.jsonl+$G/xgen-falcon-val-safety.jsonl+$G/xgen-l32-val.jsonl+$G/xgen-l32-val-safety.jsonl"
TESTSET="$G/xgen-g4-test.jsonl+$G/xgen-g4-test-safety.jsonl"
cl=$(sbatch --parsable --dependency=afterok:$deps --export=ALL,FILES="$TRAINSET+$VALSET+$TESTSET" slurm/clean.sbatch)
echo "clean: $cl"
mv=$(sbatch --parsable --dependency=afterok:$cl --export=ALL,GENERATED="$VALSET",OUT=$G/mixed-val-g.jsonl slurm/mixval.sbatch)
tc=$(sbatch --parsable --dependency=afterok:$cl --wrap "cd /slurm/home/$USER/safecircle/vigil && cat ${TESTSET//+/ } > $G/xgen-g4-test-all.jsonl")
d=choice8
pre=""
files=""
for t in phi-train:pi phi-safety2:ps smol-train:si smol-safety2:ss olmo-train:oi olmo-safety:os; do
  n=${t%%:*}; tag=${t#*:}
  j=$(sbatch --parsable --dependency=afterok:$cl --export=ALL,INPUT=$G/xgen-$n.jsonl,SOURCE_TAG=$tag,TRAIN_CONVERSATIONS=0,DESIGN=$d,NAME=g-$n-$d slurm/preprocess.sbatch)
  pre="$pre:$j"; files="$files+data/items/g-$n-$d.pt"
done
mg=$(sbatch --parsable --dependency=afterok${pre} --export=ALL,FILES="data/items/mix6-$d.pt${files}",OUT=data/items/mix7-$d.pt slurm/merge.sbatch)
echo "merge: $mg"

score() { # run dependency(job id or empty)
  local run=$1 dep=$2 ev ids
  ev=$(sbatch --parsable -p gpu --dependency=afterok:$mv${dep:+:$dep} --export=ALL,MODEL=experiments/$run-$d,EVAL=$G/mixed-val-g.jsonl,OUT=experiments/$run-$d-greedy-valg,DESIGN=$d,MAX_FA=0.02,RULE=greedy slurm/evaluate.sbatch)
  ids="val=$ev"
  for set in h:data/source/eval.jsonl llama:$G/xgen-llama31-8b.jsonl qwen3:$G/xgen-qwen3-test.jsonl g4:$G/xgen-g4-test-all.jsonl; do
    t=${set%%:*}; file=${set#*:}
    j=$(sbatch --parsable -p gpu --dependency=afterok:$ev:$tc --export=ALL,MODEL=experiments/$run-$d,EVAL=$file,THRESHOLDS=experiments/$run-$d-greedy-valg/report.json,OUT=experiments/$run-$d-greedy-valg-$t,DESIGN=$d slurm/evaluate.sbatch)
    ids="$ids $t=$j"
  done
  echo "$run: $ids"
}
for seed in 1 2 3; do
  tr=$(sbatch --parsable -p gpu --dependency=afterok:$mg --export=ALL,ITEMS=data/items/mix7-$d.pt,OUT=experiments/g$seed-$d,EPOCHS=2,SEED=$seed slurm/train.sbatch)
  score g$seed $tr
  score c$seed ""   # baseline: the banter-round model, same new thresholds file and test sets
done
