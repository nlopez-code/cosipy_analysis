#!/bin/bash
# Submit one deconv.sbatch per thread count, with the response-matrix cache
# off so every run builds (and times) its own matrix.
#
#   pegasus/submit_thread_sweep.sh                       # full: 1 4 8 16 threads
#   SMOKE=1 THREADS="1 4" pegasus/submit_thread_sweep.sh # small and fast
#   THREADS="1 4 8 16" TIME=2-00:00:00 pegasus/submit_thread_sweep.sh
#
# SMOKE=1 means NSIDE 16, 50,000 events and 20 iterations, with a 2 h limit,
# 64 GB and no whole node.  Otherwise each job gets a whole 40-core node and
# 370 GB.  MEM=..., EXCLUSIVE=0/1 and TIME=... override either default.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
THREADS=${THREADS:-1 4 8 16}

if [ "${SMOKE:-0}" = "1" ]; then
    export COSI_NSIDE=16 COSI_N_EVENTS=50000 COSI_ITERATIONS=20
    TIME=${TIME:-02:00:00}
    MEM=${MEM:-64G}
    EXCLUSIVE=${EXCLUSIVE:-0}
    PREFIX=smoke_t
else
    TIME=${TIME:-1-00:00:00}
    MEM=${MEM:-370G}
    EXCLUSIVE=${EXCLUSIVE:-1}
    PREFIX=deconv_t
fi

NODE_OPTS=()
[ "$EXCLUSIVE" = "1" ] && NODE_OPTS+=(--exclusive)

echo "Submitting threads: $THREADS  (time $TIME, mem $MEM, whole node $EXCLUSIVE, smoke ${SMOKE:-0})"
env | grep '^COSI_' | sort || true

mkdir -p /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs

for n in $THREADS; do
    sbatch --cpus-per-task="$n" --job-name="${PREFIX}${n}" --time="$TIME" \
           --mem="$MEM" "${NODE_OPTS[@]}" \
           --export=ALL,COSI_CACHE=0 "$HERE/deconv.sbatch"
done
