#!/bin/bash -l
#SBATCH -p nano
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J iface_tests
#SBATCH -o /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs/%x_%j.out
#
# The unbinned interface tests (Mono + MPI) on a compute node.  They use a
# fake IRF, so they need little memory.  Run in the batch step (not srun):
# mpi4py initializes MPI on import, which works here.  Then the one test
# that needs real MPI (test_real_mpi_matches_serial) under mpirun -n 3.
#
#   sbatch pegasus/iface_tests.sbatch

source /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/pegasus/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "host $(hostname)  job $SLURM_JOB_ID  $(date -Is)"
cd "$COSIPY_ROOT" || exit 1
git log --oneline -1
git status --short
FAILED=0

echo; echo "=== pytest (serial)"
python -u -m pytest -v -rs \
    tests/interfaces/test_unbinned_image_data_interface_mono.py \
    tests/interfaces/test_unbinned_image_data_interface_mpi.py
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

echo; echo "=== pytest under mpirun -n 3 (real MPI)"
mpirun -n 3 --bind-to none python -u -m pytest -q -rs -p no:cacheprovider \
    tests/interfaces/test_unbinned_image_data_interface_mpi.py::test_real_mpi_matches_serial
s=$?; echo "exit $s"; [ $s -eq 0 ] || FAILED=1

echo; echo "$(date -Is) interface tests $([ $FAILED -eq 0 ] && echo PASSED || echo FAILED)"
exit $FAILED
