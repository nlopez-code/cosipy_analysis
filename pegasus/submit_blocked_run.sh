#!/bin/bash
# Build the response matrix as a job array of pixel-row blocks, then run the
# deconvolution on the assembled matrix once every block has finished.
#
#   N_BLOCKS=16 pegasus/submit_blocked_run.sh
#   SMOKE=1 N_BLOCKS=4 pegasus/submit_blocked_run.sh
#   COSI_NSIDE=64 N_BLOCKS=64 MAX_PARALLEL=16 pegasus/submit_blocked_run.sh
#
# Block tasks are small (default 4 CPUs, 64 GB, 4 h), so they fit on the
# 96 GB nodes and start sooner than whole-node jobs.  The deconvolution job
# holds the full matrix and the IRF, so it gets more memory (default 370 GB,
# 4 CPUs, no whole node).  It starts only if every block task succeeds
# (--dependency=afterok); if one fails, it stays pending with reason
# DependencyNeverSatisfied: scancel it, fix the cause, and resubmit -- finished
# blocks are reused only if you resubmit just the missing indices by hand
# (sbatch --array=<list> ...), since this script always submits them all.
#
# Settings:
#   N_BLOCKS      number of blocks (default 16)
#   MAX_PARALLEL  at most this many block tasks at once (default: no limit)
#   BLOCK_CPUS, BLOCK_MEM, BLOCK_TIME     per block task (4, 64G, 04:00:00)
#   DECONV_CPUS, DECONV_MEM, DECONV_TIME  the deconvolution (4, 370G, 1-00:00:00)
#   EXCLUSIVE=1   give the deconvolution a whole node
#   SMOKE=1       NSIDE 16, 50,000 events, 20 iterations; deconvolution 64G, 2 h
#   COSI_*        passed through to run_deconvolution.py (e.g. COSI_NSIDE)

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

N_BLOCKS=${N_BLOCKS:-16}
BLOCK_CPUS=${BLOCK_CPUS:-4}
BLOCK_MEM=${BLOCK_MEM:-64G}
BLOCK_TIME=${BLOCK_TIME:-04:00:00}
DECONV_CPUS=${DECONV_CPUS:-4}

if [ "${SMOKE:-0}" = "1" ]; then
    export COSI_NSIDE=16 COSI_N_EVENTS=50000 COSI_ITERATIONS=20
    DECONV_MEM=${DECONV_MEM:-64G}
    DECONV_TIME=${DECONV_TIME:-02:00:00}
    PREFIX=smoke_
else
    DECONV_MEM=${DECONV_MEM:-370G}
    DECONV_TIME=${DECONV_TIME:-1-00:00:00}
    PREFIX=
fi

NODE_OPTS=()
[ "${EXCLUSIVE:-0}" = "1" ] && NODE_OPTS+=(--exclusive)

ARRAY="0-$((N_BLOCKS - 1))${MAX_PARALLEL:+%$MAX_PARALLEL}"

echo "Blocks: $N_BLOCKS (array $ARRAY; $BLOCK_CPUS cpus, $BLOCK_MEM, $BLOCK_TIME each)"
echo "Deconvolution: $DECONV_CPUS cpus, $DECONV_MEM, $DECONV_TIME, whole node ${EXCLUSIVE:-0}"
env | grep '^COSI_' | sort || true

mkdir -p /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs
export COSI_N_BLOCKS=$N_BLOCKS

array_id=$(sbatch --parsable --array="$ARRAY" --job-name="${PREFIX}resp_b${N_BLOCKS}" \
           --cpus-per-task="$BLOCK_CPUS" --mem="$BLOCK_MEM" --time="$BLOCK_TIME" \
           --export=ALL "$HERE/response_block.sbatch")
echo "Submitted block array $array_id"

deconv_id=$(sbatch --parsable --dependency="afterok:$array_id" \
            --job-name="${PREFIX}deconv_b${N_BLOCKS}" \
            --cpus-per-task="$DECONV_CPUS" --mem="$DECONV_MEM" --time="$DECONV_TIME" \
            "${NODE_OPTS[@]}" --export=ALL,COSI_CACHE=0 "$HERE/deconv.sbatch")
echo "Submitted deconvolution $deconv_id (starts after $array_id succeeds)"
