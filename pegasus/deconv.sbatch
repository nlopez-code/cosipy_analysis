#!/bin/bash -l
#SBATCH -p cpu
#SBATCH --ntasks=1
#SBATCH --mem=370G
#SBATCH --exclude=hcc001,hmm[002-004]
#SBATCH -t 1-00:00:00
#SBATCH -J deconv
#SBATCH -o /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs/%x_%j.out
#
# One run_deconvolution.py run on a 40-core / ~385 GB node.  The thread count
# comes from --cpus-per-task; settings come from COSI_* variables (see the
# script's docstring).  Normally submitted by submit_thread_sweep.sh, which
# adds --exclusive (a whole node, for clean timings) and sets --mem:
#
#   sbatch --cpus-per-task=8 --exclusive pegasus/deconv.sbatch
#
# The full run needs ~96 GB: the 19.3 GB IRF plus load overhead, the 23.6 GB
# response matrix and the events.

source /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/pegasus/env.sh

export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export $v=$SLURM_CPUS_PER_TASK
done

export COSI_NTHREADS=${COSI_NTHREADS:-$SLURM_CPUS_PER_TASK}
export COSI_RUN_TAG=${COSI_RUN_TAG:-t${COSI_NTHREADS}${COSI_N_BLOCKS:+_b${COSI_N_BLOCKS}}_j${SLURM_JOB_ID}}

echo "host $(hostname)  job $SLURM_JOB_ID  cpus $SLURM_CPUS_PER_TASK  $(date -Is)"
lscpu | head -n 20
free -g
env | grep '^COSI_' | sort

cd "$COSI_BASE/cosipy_analysis" || exit 1
FORCE_COLOR=1 COLUMNS=160 python run_deconvolution.py
status=$?

echo "$(date -Is) exit $status"
exit $status
