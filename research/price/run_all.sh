#!/bin/sh
# Re-run all price methods (data downloads: ../shared/market_data.py fuel | neighbours | outages DE_LU FR)
cd "$(dirname "$0")"; PY=../../energy-arena-participate/.venv/bin/python
for m in 01_naive 02_lear 03_gbdt 04_chronos 05_chronos_mlp 02_lear_plus 03_gbdt_plus; do
  $PY -u run.py $m > logs/$m.log 2>&1
done
$PY compare.py
