#!/bin/zsh
# Whole wind ladder for both kinds. GPU chain (Chronos 05 → 06, onshore then offshore) runs next to the
# CPU chain (00 → 04, onshore then offshore). Then ref, 07, compare.   Usage: ./run_all.sh
cd "${0:A:h}"; P=../../energy-arena-participate/.venv/bin/python
run() { mkdir -p $1/$2; /usr/bin/time -p $P run.py $1 $2 > $1/$2/run.log 2>&1 }
for k in onshore offshore; do $P -c "import common as C; C.build('$k', refresh=True)" > logs/build_$k.log 2>&1; done
( for k in onshore offshore; do for m in 05_chronos 06_chronos_mlp; do run $k $m; done; done ) &
( for k in onshore offshore; do for m in 00_naive 01_ridge 02_kalman 03_gbdt 04_mlp ref_tso; do run $k $m; done; done ) &
wait
for k in onshore offshore; do run $k 07_ensemble; done
for k in onshore offshore; do run $k 09_phys_resid; run $k 09_phys_resid_rl; done   # also writes 08_physics
$P diag_curtailment.py > logs/diag_curtailment.log 2>&1
$P diag_physics.py > logs/diag_physics.log 2>&1
$P compare.py > logs/compare.log 2>&1
echo ALL DONE
