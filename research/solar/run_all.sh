#!/bin/zsh
# Runs the whole solar ladder. GPU chain (05 → 06) and CPU chain (00 → 04) in parallel; then ref, 07, compare.
cd "${0:A:h}"; P=../../energy-arena-participate/.venv/bin/python
until grep -q "actual DONE" logs/download_entsoe_actual.log 2>/dev/null; do sleep 20; done
$P -c "import common as C; C.build(refresh=True)" > logs/build.log 2>&1
( for m in 05_chronos 06_chronos_mlp; do (cd $m && /usr/bin/time -p ../$P model.py > run.log 2>&1); done ) &
( for m in 00_naive 01_ridge 02_kalman 03_gbdt 04_mlp; do (cd $m && /usr/bin/time -p ../$P model.py > run.log 2>&1); done ) &
wait
until grep -q "tso DONE" logs/download_entsoe_tso.log 2>/dev/null; do sleep 20; done
$P -c "import common as C; C.build(refresh=True)" > logs/build_tso.log 2>&1; (cd ref_tso && ../$P model.py > run.log 2>&1)
(cd 07_ensemble && ../$P model.py > run.log 2>&1)
(cd 08_pvphys && ../$P pvphys.py > build.log 2>&1 && ../$P model.py > run.log 2>&1 && ../$P model.py ens_06 >> run.log 2>&1 \
   && ../$P diagnostics.py > diagnostics.log 2>&1)
(cd 09_pvnet && ../$P model.py > run.log 2>&1 && ../$P model.py ens >> run.log 2>&1)
(cd 10_pvresid && ../$P model.py > run.log 2>&1)
$P compare.py > logs/compare.log 2>&1
echo ALL DONE
