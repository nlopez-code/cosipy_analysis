#!/bin/bash -l
#SBATCH -p cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --exclude=hcc001,hmm[002-004]
#SBATCH -t 04:00:00
#SBATCH -J resp_block
#SBATCH -o /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs/%x_%A_%a.out
#
# One block of response-matrix rows per array task.  Submitted by
# submit_blocked_run.sh, which sets --array, COSI_N_BLOCKS and the resources.
# Each task reads the events and loads the IRF, builds rows
# block_rows(npix, COSI_N_BLOCKS, SLURM_ARRAY_TASK_ID), saves them under
# $COSI_CACHE_DIR/response_<key>.blocks/ and exits.

source /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/pegasus/env.sh

export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export $v=$SLURM_CPUS_PER_TASK
done

: "${COSI_N_BLOCKS:?COSI_N_BLOCKS must be set}"
export COSI_STAGE=block
export COSI_BLOCK_INDEX=${COSI_BLOCK_INDEX:-$SLURM_ARRAY_TASK_ID}
export COSI_NTHREADS=${COSI_NTHREADS:-$SLURM_CPUS_PER_TASK}

echo "host $(hostname)  job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  block $COSI_BLOCK_INDEX of $COSI_N_BLOCKS  cpus $SLURM_CPUS_PER_TASK  $(date -Is)"
free -g
env | grep '^COSI_' | sort

cd "$COSI_BASE/cosipy_analysis" || exit 1
FORCE_COLOR=1 COLUMNS=160 python run_deconvolution.py
status=$?

echo "$(date -Is) exit $status"
exit $status
