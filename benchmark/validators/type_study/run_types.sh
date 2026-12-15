#!/bin/sh
# Study of the types, pilot: defects that only break what the type of a column declares, in adult, rrhh
# and rrhh recoded, evaluated with several schemas.  Usage: run_types.sh "<datasets>"
#
# It needs the clean tables of the bank written by ../run_all.sh in $METIS_BENCH_WORK/validators/cases.
# Schemas (levels): 1 flat (FLAT=1), 3 full (the declared schema) and inf (the schema that METIS infers,
# SCHEMA_LEVEL=inf).  The results of the paper also have levels 0 (format only) and 2 (ordinals as
# nominals), whose schema variants are not kept in metis_bank.py.
#
# Environment (all optional):
#   METIS_BENCH_WORK  work directory; the study is written to $METIS_BENCH_WORK/types (default ./bench_work)
#   METIS_BENCH_DATA  directory with the real CSV files (default data/real of the repository)
#   PY                Python with METIS (default python)
#   JOBS              parallel single-thread jobs (default 14)
HERE=$(cd "$(dirname "$0")" && pwd)
V=$(cd "$HERE/.." && pwd)
ROOT=$(cd "$V/../.." && pwd)
mkdir -p "${METIS_BENCH_WORK:-bench_work}"
S=$(cd "${METIS_BENCH_WORK:-bench_work}" && pwd)
export METIS_BENCH_WORK="$S" METIS_BENCH_DATA="${METIS_BENCH_DATA:-$ROOT/data/real}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$ROOT"
T=$S/types; L=$T/log
PY=${PY:-python}; JOBS=${JOBS:-14}
DSS="${1:-adult rrhh rrhh_cod}"
mkdir -p $L $T/res $T/cases
rm -f $T/done
cd "$ROOT"
for d in $DSS; do
  case $d in *_cod) $PY $HERE/make_type_cases.py ${d%_cod} $S/validators/cases $T/cases cod ;; *) $PY $HERE/make_type_cases.py $d $S/validators/cases $T/cases ;; esac
done > $L/gen.log 2>&1
levels() { case $1 in *_cod) echo "3 inf" ;; *) echo "1 3 inf" ;; esac; }
job() {  # dataset level k_from k_to label
  case $2 in 1) E="FLAT=1" ;; inf) E="SCHEMA_LEVEL=inf" ;; *) E="" ;; esac
  echo "$E $PY $V/metis_bank.py $T/cases/$1 $T/res/$5.jsonl $3 $4 > $L/$5.log 2>&1"
}
for d in $DSS; do for n in $(levels $d); do job $d $n 0 0 cal_${d}_n$n; done; done | xargs -P $JOBS -I{} sh -c "{}"
for k in 0 1 2 3 4; do for d in $DSS; do for n in $(levels $d); do job $d $n $k $((k+1)) ${d}_n${n}_$k; done; done; done | xargs -P $JOBS -I{} sh -c "{}"
grep -l "Traceback" $L/*.log > $L/errors.txt
cat $T/res/*.jsonl | wc -l > $L/counts.txt
echo DONE > $T/done
