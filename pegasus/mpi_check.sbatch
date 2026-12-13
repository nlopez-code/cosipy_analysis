#!/bin/bash -l
#SBATCH -p cpu
#SBATCH --exclude=hcc001,hmm[002-004]
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -J mpi_check
#SBATCH -o /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs/%x_%j.out
#
# Small check that MPI mode works before the node scaling job: mpi4py
# initializes on a compute node (alone and under mpirun), and a 2-rank
# COSI_MPI=1 run agrees with a serial run of the same settings, in the same
# allocation.  NSIDE 8, 5,000 events, 3 iterations, 2 IRF threads.
# On cpu, not nano: idle nano nodes were found with 1-27 GB of their 96 GB
# actually free (record 09), too little to load the IRF.
#
#   sbatch pegasus/mpi_check.sbatch

export COSI_LOAD_MPI=1
source /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/pegasus/env.sh

T=2
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export $v=$T
done
export COSI_NSIDE=8 COSI_N_EVENTS=5000 COSI_ITERATIONS=3 COSI_CACHE=0 COSI_NTHREADS=$T

echo "host $(hostname)  job $SLURM_JOB_ID  tasks $SLURM_NTASKS x $SLURM_CPUS_PER_TASK cpus  $(date -Is)"
which mpirun python; mpirun --version | head -1
python -c "import mpi4py; print('mpi4py', mpi4py.__version__)"

FAILED=0
step() { echo; echo "=== $1  $(date -Is)"; }

step "mpi4py alone (singleton init, as pytest would do)"
timeout 120 python -c "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.Get_rank(), 'of', MPI.COMM_WORLD.Get_size(), '|', MPI.Get_library_version().splitlines()[0])"
echo "exit $?"

step "mpirun -n 2 hello"
timeout 120 mpirun -n 2 --bind-to none python -c "from mpi4py import MPI; c = MPI.COMM_WORLD; print('rank', c.Get_rank(), 'of', c.Get_size(), 'sum', c.allreduce(c.Get_rank() + 1))"
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

cd "$COSI_BASE/cosipy_analysis" || exit 1

step "serial, 1 x $T"
COSI_RUN_TAG=mpicheck_r1t${T}_j${SLURM_JOB_ID} COLUMNS=160 python run_deconvolution.py
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

step "MPI, 2 x $T"
COSI_MPI=1 COSI_RUN_TAG=mpicheck_r2t${T}_j${SLURM_JOB_ID} COLUMNS=160 \
    timeout 1200 mpirun -n 2 --bind-to none -x COSI_MPI -x COSI_RUN_TAG python run_deconvolution.py
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

step "compare"
python -I pegasus/compare_thread_runs.py "$COSI_RESULTS_ROOT"/*_mpicheck_r*_j${SLURM_JOB_ID}
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

echo; echo "$(date -Is) mpi check $([ $FAILED -eq 0 ] && echo PASSED || echo FAILED)"
exit $FAILED
