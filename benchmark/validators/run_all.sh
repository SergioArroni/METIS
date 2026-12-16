#!/bin/sh
# Whole run of both benchmarks with the stratified split.
#  1. the bank of known defects, the cases of the study of alternative metrics, the privacy and utility
#     bank and the local nuances
#  2. calibrations (bank, bank without types, privacy and utility bank and generator benchmark), one
#     process per table
#  3. a queue of single-thread jobs: METIS, METIS without types, alternative metrics, candidate metrics,
#     SDMetrics, SynthEval, synthcity, privacy and utility bank, local nuances, generator benchmark, the
#     levels 0 and 2 of the type schema and the extra evaluation seeds
#  4. the parts are merged
#
# Environment (all optional):
#   METIS_BENCH_WORK  work directory where everything is written (default ./bench_work)
#   METIS_BENCH_DATA  directory with the real CSV files (default data/real of the repository)
#   METIS_BENCH_RUNS  output of the generator benchmark (default $METIS_BENCH_WORK/runs)
#   PY                Python with METIS (default python)
#   PY_SDV            Python with SDMetrics and SynthEval (default $PY)
#   PY_SC             Python with synthcity (default $PY)
#   JOBS              parallel single-thread jobs of the queue (default 14)
#   EXTRA_SEEDS       offsets of the extra evaluation seeds of the bank (default "1000 2000"; empty to skip)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODELS=$ROOT/benchmark/models
mkdir -p "${METIS_BENCH_WORK:-bench_work}"
S=$(cd "${METIS_BENCH_WORK:-bench_work}" && pwd)
export METIS_BENCH_WORK="$S" METIS_BENCH_DATA="${METIS_BENCH_DATA:-$ROOT/data/real}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$ROOT"
V=$S/validators; W=$S/metis; B=$S/benchmark
PY=${PY:-python}; PY_SDV=${PY_SDV:-$PY}; PY_SC=${PY_SC:-$PY}; JOBS=${JOBS:-14}
EXTRA_SEEDS=${EXTRA_SEEDS-1000 2000}
mkdir -p $V $W $B/res $B/log $S/log
cd "$ROOT"

# 1. generation
for d in rrhh cardio telco adult airbnb; do
  ($PY $HERE/make_cases.py $d $V/cases && $PY $HERE/make_cases_het.py $d $V/cases \
   && $PY $HERE/make_cases_dose.py $d $V/cases && $PY $HERE/to_csv.py $V/cases/$d \
   && $PY $HERE/make_cases_alt_metrics.py $d $V/cases $V/cases_alt \
   && $PY $HERE/make_cases_privutil.py $V/cases/$d $W/pu/cases \
   && $PY $HERE/make_cases_nuances.py $V/cases/$d $W/nuances/cases) > $S/log/gen_$d.log 2>&1 &
done
wait
grep -l "Traceback\|Error" $S/log/gen_*.log > $S/log/gen_errors.txt
tail -n 3 $S/log/gen_*.log > $S/log/gen_summary.txt

# 2. calibrations
mkdir -p $W/res/parts $W/res_estudio $W/pu/res $W/nuances/res $V/res2/parts $V/res_estudio $V/res_sc/parts
for s in $EXTRA_SEEDS; do mkdir -p $S/seeds/s$s/parts; done
pids=""
for d in rrhh cardio telco adult airbnb; do
  $PY $HERE/metis_bank.py $V/cases/$d $W/res/parts/cal_$d.jsonl 0 0 > $S/log/cal_$d.log 2>&1 &
  pids="$pids $!"
  FLAT=1 $PY $HERE/metis_bank.py $V/cases/$d $W/res/parts/cal_flat_$d.jsonl 0 0 > $S/log/cal_flat_$d.log 2>&1 &
  pids="$pids $!"
  EXTRA_UTILITY=1 $PY $HERE/metis_bank.py $W/pu/cases/$d $W/pu/res/cal_$d.jsonl 0 0 > $S/log/cal_pu_$d.log 2>&1 &
  pids="$pids $!"
done
for d in cardio airbnb telco rrhh adult; do
  $PY $MODELS/evaluate_metis.py cal $d > $B/log/cal_$d.log 2>&1 &
  pids="$pids $!"
done
wait $pids
# calibrations of the levels 0 and 2 of the type schema, at most JOBS at a time
for d in rrhh cardio telco adult airbnb; do for n in 0 2; do
  echo "SCHEMA_LEVEL=$n $PY $HERE/metis_bank.py $V/cases/$d $W/res/parts/cal_n${n}_$d.jsonl 0 0 > $S/log/cal_n${n}_$d.log 2>&1"
done; done | xargs -P $JOBS -I{} sh -c "{}"
tail -n 2 $S/log/cal_*.log $B/log/cal_*.log > $S/log/cal_summary.txt

# 3. queue
{
  for k in 0 1 2 3 4; do for d in rrhh cardio telco adult airbnb; do
    echo "$PY $HERE/metis_bank.py $V/cases/$d $W/res/parts/metis_${d}_$k.jsonl $k $((k+1))"
    echo "FLAT=1 $PY $HERE/metis_bank.py $V/cases/$d $W/res/parts/plano_${d}_$k.jsonl $k $((k+1))"
    echo "$PY $HERE/metis_bank.py $V/cases_alt/$d $W/res_estudio/metis_est_${d}_$k.jsonl $k $((k+1))"
    echo "cd $V && $PY $HERE/candidate_metrics.py cases/$d res_estudio/nuevas_${d}_$k.jsonl $k $((k+1))"
    echo "cd $V && $PY $HERE/candidate_metrics.py cases_alt/$d res_estudio/nuevas_est_${d}_$k.jsonl $k $((k+1))"
    echo "cd $V && $PY_SDV $HERE/evaluate_bank.py sdmetrics cases/$d res2/parts/sdm_${d}_$k.jsonl $k $((k+1))"
    echo "cd $V && $PY_SDV $HERE/evaluate_bank.py syntheval cases/$d res2/parts/se_${d}_$k.jsonl $k $((k+1))"
    echo "cd $V && CUDA_VISIBLE_DEVICES= $PY_SC $HERE/evaluate_bank.py synthcity cases/$d res_sc/parts/sc_${d}_$k.jsonl $k $((k+1))"
    echo "EXTRA_UTILITY=1 $PY $HERE/metis_bank.py $W/pu/cases/$d $W/pu/res/m_${d}_$k.jsonl $k $((k+1))"
    echo "$PY $HERE/metis_bank.py $W/nuances/cases/$d $W/nuances/res/m_${d}_$k.jsonl $k $((k+1))"
    for n in 0 2; do
      echo "SCHEMA_LEVEL=$n $PY $HERE/metis_bank.py $V/cases/$d $W/res/parts/n${n}_${d}_$k.jsonl $k $((k+1))"
    done
    for s in $EXTRA_SEEDS; do
      echo "SEED_OFFSET=$s $PY $HERE/metis_bank.py $V/cases/$d $S/seeds/s$s/parts/metis_${d}_$k.jsonl $k $((k+1))"
      echo "cd $V && SEED_OFFSET=$s $PY_SDV $HERE/evaluate_bank.py sdmetrics cases/$d $S/seeds/s$s/parts/sdm_${d}_$k.jsonl $k $((k+1))"
      echo "cd $V && SEED_OFFSET=$s $PY_SDV $HERE/evaluate_bank.py syntheval cases/$d $S/seeds/s$s/parts/se_${d}_$k.jsonl $k $((k+1))"
      echo "cd $V && SEED_OFFSET=$s CUDA_VISIBLE_DEVICES= $PY_SC $HERE/evaluate_bank.py synthcity cases/$d $S/seeds/s$s/parts/sc_${d}_$k.jsonl $k $((k+1))"
    done
  done; done
  for d in cardio airbnb telco rrhh adult; do
    n=4; [ $d = rrhh ] && n=2; [ $d = adult ] && n=6
    i=0; while [ $i -lt $n ]; do
      echo "$PY $MODELS/evaluate_metis.py eval $d $B/res/m_${d}_$i.jsonl $i/$n"
      i=$((i+1))
    done
  done
} > $S/log/queue.txt
i=0
while IFS= read -r job; do
  i=$((i+1)); echo "$job > $S/log/t_$i.log 2>&1"
done < $S/log/queue.txt | xargs -P $JOBS -I{} sh -c "{}"

# 4. merged parts
cat $W/res/parts/metis_*.jsonl > $W/res/metis.jsonl
cat $W/res/parts/plano_*.jsonl > $W/res/metis_plano_todos.jsonl
cat $V/res2/parts/sdm_*.jsonl > $V/res2/sdm2_todos.jsonl
cat $V/res2/parts/se_*.jsonl > $V/res2/syntheval.jsonl
cat $V/res_sc/parts/sc_*.jsonl > $V/res_sc/synthcity.jsonl
for n in 0 2; do cat $W/res/parts/n${n}_*.jsonl > $W/res/metis_n$n.jsonl; done
for s in $EXTRA_SEEDS; do
  R=$S/seeds/s$s
  cat $R/parts/metis_*.jsonl > $R/metis.jsonl
  cat $R/parts/sdm_*.jsonl > $R/sdm2_todos.jsonl
  cat $R/parts/se_*.jsonl > $R/syntheval.jsonl
  cat $R/parts/sc_*.jsonl > $R/synthcity.jsonl
done
ln -sf $V/res2/sdm2_todos.jsonl $W/res/sdm2_todos.jsonl
ln -sf $V/res2/syntheval.jsonl $W/res/syntheval.jsonl
for f in $V/res_estudio/nuevas_*.jsonl; do ln -sf $f $W/res_estudio/; done
grep -l "Traceback" $S/log/t_*.log > $S/log/errors.txt
wc -l $W/res/metis.jsonl $W/res/metis_plano_todos.jsonl $V/res2/*.jsonl $V/res_sc/synthcity.jsonl $B/res/m_*.jsonl $W/pu/res/m_*.jsonl $W/nuances/res/m_*.jsonl > $S/log/counts.txt
echo DONE > $S/log/done
