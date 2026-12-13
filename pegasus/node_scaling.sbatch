#!/bin/bash -l
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=160G
#SBATCH --exclude=hcc001,hmm[002-004]
#SBATCH -t 08:00:00
#SBATCH -J node_scaling
#SBATCH -o /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs/%x_%j.out
#
# Thread sweep and MPI ranks x threads on ONE node, in one allocation, so
# every configuration is timed on the same hardware (shared node, 16 cores;
# no whole-node wait).  Each step is a full run_deconvolution.py run (not
# blocked) with its own results directory and log:
#
#   serial   COSI_NTHREADS = 1, 4, 8, 16
#   MPI      ranks x threads = 2x8, 4x4, 8x2   (COSI_MPI=1, mpirun)
#   procs    COSI_NPROCS = PROC_LIST, 1 thread  (forked workers; off by default)
#
# Settings come from COSI_* (default: the NSIDE 16 smoke, 50,000 events,
# 20 iterations, cache off).  Override the lists with THREAD_LIST /
# MPI_LIST ("ranks:threads ...") / PROC_LIST, e.g. MPI_LIST="2:8" for a
# quick run, or for the process sweep:
#   sbatch --export=ALL,THREAD_LIST="1 8 16",MPI_LIST=,PROC_LIST="4 8 16" pegasus/node_scaling.sbatch
# A failed step does not stop the next one.  Compare afterwards with
#   python pegasus/compare_thread_runs.py $COSI_RESULTS_ROOT/*_ns_*_j<jobid>
#
#   sbatch pegasus/node_scaling.sbatch

export COSI_LOAD_MPI=1
source /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/pegasus/env.sh

export COSI_NSIDE=${COSI_NSIDE:-16} COSI_N_EVENTS=${COSI_N_EVENTS:-50000}
export COSI_ITERATIONS=${COSI_ITERATIONS:-20} COSI_CACHE=0
THREAD_LIST=${THREAD_LIST:-"1 4 8 16"}
MPI_LIST=${MPI_LIST-"2:8 4:4 8:2"}
PROC_LIST=${PROC_LIST:-}
LOGDIR=$COSI_BASE/cosipy_analysis/test_results/logs
JOB=$SLURM_JOB_ID

echo "host $(hostname)  job $JOB  $SLURM_NTASKS tasks  $(date -Is)"
lscpu | head -n 20
free -g
# Which cores (and sockets) this allocation got -- record 11's 16-thread run
# was 3x slower than 8 threads; this shows whether the cores span sockets.
echo "allowed cpus: $(taskset -cp $$ | sed 's/.*: //')"
command -v numactl > /dev/null && numactl --show
env | grep '^COSI_' | sort
echo "threads: $THREAD_LIST   mpi: $MPI_LIST   procs: $PROC_LIST"

set_threads() {
    for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS; do
        export $v=$1
    done
    export COSI_NTHREADS=$1
}

cd "$COSI_BASE/cosipy_analysis" || exit 1
FAILED=0

for t in $THREAD_LIST; do
    set_threads "$t"
    tag=ns_r1t${t}_j${JOB}
    echo; echo "=== serial 1 x $t -> $LOGDIR/node_scaling_${JOB}_r1t${t}.out  $(date -Is)"
    COSI_RUN_TAG=$tag FORCE_COLOR=1 COLUMNS=160 python run_deconvolution.py \
        > "$LOGDIR/node_scaling_${JOB}_r1t${t}.out" 2>&1
    s=$?; echo "exit $s  $(date -Is)"; [ $s -eq 0 ] || FAILED=1
done

for rt in $MPI_LIST; do
    r=${rt%%:*}; t=${rt##*:}
    set_threads "$t"
    tag=ns_r${r}t${t}_j${JOB}
    echo; echo "=== MPI $r x $t -> $LOGDIR/node_scaling_${JOB}_r${r}t${t}.out  $(date -Is)"
    COSI_MPI=1 COSI_RUN_TAG=$tag FORCE_COLOR=1 COLUMNS=160 \
        mpirun -n "$r" --bind-to none python run_deconvolution.py \
        > "$LOGDIR/node_scaling_${JOB}_r${r}t${t}.out" 2>&1
    s=$?; echo "exit $s  $(date -Is)"; [ $s -eq 0 ] || FAILED=1
done

for p in $PROC_LIST; do
    set_threads 1
    tag=ns_r1p${p}t1_j${JOB}
    echo; echo "=== procs $p x 1 thread -> $LOGDIR/node_scaling_${JOB}_r1p${p}t1.out  $(date -Is)"
    COSI_NPROCS=$p COSI_RUN_TAG=$tag FORCE_COLOR=1 COLUMNS=160 python run_deconvolution.py \
        > "$LOGDIR/node_scaling_${JOB}_r1p${p}t1.out" 2>&1
    s=$?; echo "exit $s  $(date -Is)"; [ $s -eq 0 ] || FAILED=1
done

echo; echo "=== compare  $(date -Is)"
python -I pegasus/compare_thread_runs.py "$COSI_RESULTS_ROOT"/*_ns_r*_j${JOB}
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

echo; echo "$(date -Is) node scaling $([ $FAILED -eq 0 ] && echo PASSED || echo FAILED)"
exit $FAILED
