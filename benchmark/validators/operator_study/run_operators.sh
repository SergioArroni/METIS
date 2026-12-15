#!/bin/sh
# The two studies of the aggregation operators with the current METIS (ordinal defects, 2,400 evaluations;
# injected leaks, 288), and their reading with family_floors.py and analyze_privacy.py.
#
# Environment (all optional):
#   METIS_BENCH_WORK  work directory; the studies are written to $METIS_BENCH_WORK/operators (default ./bench_work)
#   METIS_BENCH_DATA  directory with the real CSV files (default data/real of the repository)
#   PY                Python with METIS (default python)
#   JOBS              parallel single-thread jobs (default 14)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
mkdir -p "${METIS_BENCH_WORK:-bench_work}/operators"
O=$(cd "${METIS_BENCH_WORK:-bench_work}/operators" && pwd)
PY=${PY:-python}; JOBS=${JOBS:-14}
export METIS_BENCH_DATA="${METIS_BENCH_DATA:-$ROOT/data/real}"
export PYTHONPATH="$ROOT" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 METIS_N_JOBS=1 LOKY_MAX_CPU_COUNT=1 PYTHONWARNINGS=ignore
cd "$O"
mkdir -p ord priv log
{
  for k in 0 1 2 3 4 5 6 7; do
    for d in adult cardio rrhh; do echo "$PY $HERE/ordinal_study.py $d ord/${d}_$k.jsonl $((k+1)) $k > log/ord_${d}_$k.log 2>&1"; done
  done
  for k in 0 1 2 3 4 5 6 7; do
    for d in adult cardio telco rrhh; do echo "$PY $HERE/privacy_study.py $d priv/${d}_$k.jsonl $((k+1)) $k > log/priv_${d}_$k.log 2>&1"; done
  done
} > log/queue.txt
xargs -P $JOBS -I{} sh -c "{}" < log/queue.txt
$PY $HERE/family_floors.py ord fidelity casi_copia > res_fid_l12.txt 2>&1
$PY $HERE/family_floors.py ord fidelity casi_copia mean/mean > res_fid_l3.txt 2>&1
$PY $HERE/family_floors.py priv privacy "" > res_priv.txt 2>&1
$PY $HERE/analyze_privacy.py priv > res_priv_delta.txt 2>&1
wc -l ord/*.jsonl priv/*.jsonl | tail -1 > counts.txt
grep -l "Traceback" log/*.log res_*.txt > errors.txt 2>/dev/null
echo DONE > done
