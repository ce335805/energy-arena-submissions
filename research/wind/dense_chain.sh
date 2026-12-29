#!/bin/zsh
# Dense-grid onshore experiment: wait for the Open-Meteo previous-runs API, download, then 01 ridge + 08/09 physics(+NN).
cd "${0:A:h}"; P=../../energy-arena-participate/.venv/bin/python; export WIND_GRID=dense
U='https://previous-runs-api.open-meteo.com/v1/forecast?latitude=52&longitude=10&hourly=wind_speed_100m_previous_day1&start_date=2024-03-01&end_date=2024-03-02'
for i in {1..90}; do
  c=$(curl -s -m 30 -o /dev/null -w "%{http_code}" "$U"); echo "$(date +%H:%M) API $c"; [[ $c == 200 ]] && break; sleep 120
done
$P -u cells.py || exit 1
$P -c "import common as C; C.build('onshore', refresh=True)" || exit 1
for m in 01_ridge 09_phys_resid; do mkdir -p onshore/${m}_dense; $P -u run.py onshore $m > onshore/${m}_dense/run.log 2>&1 || exit 1; done
echo CHAIN DONE
