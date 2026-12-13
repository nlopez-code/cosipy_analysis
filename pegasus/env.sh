# Source this (do not run it): sets up the cosipy env and the COSI_* paths
# that run_deconvolution.py reads.
#
#   source pegasus/env.sh

export COSI_BASE=${COSI_BASE:-/scratch/guiriecgrp/g24626294/cosi}

module load miniforge3/26.5.3-0
eval "$(conda shell.bash hook)"
conda activate ~/envs/cosipy

# Open MPI for mpi4py (built against this module).  Loaded by default: once
# mpi4py is installed, cosipy.image_deconvolution imports it (dataIF_Parallel),
# and without libmpi that import raises RuntimeError, which cosipy's
# "except ModuleNotFoundError" does not catch -- every deconvolution import
# fails (test_results/12).  COSI_LOAD_MPI=0 skips it.
# mpi4py initializes MPI on import: that works in a batch step (sbatch) and
# under mpirun, but in an srun step the process died silently (record 12).
if [ "${COSI_LOAD_MPI:-1}" = "1" ]; then
    module load openmpi/gcc/64/4.1.6
fi

export PIP_CACHE_DIR=$COSI_BASE/cache/pip
export CONDA_PKGS_DIRS=$COSI_BASE/cache/conda

# The cosipy checkout run_deconvolution.py puts first on sys.path.
export COSIPY_ROOT=$COSI_BASE/NicoFork

export COSI_DATA_DIR=$COSI_BASE/testData
export COSI_IRF_PATH=$COSI_DATA_DIR/response/ResponseContinuum.area.relative.nonsparse.h5
export COSI_CACHE_DIR=$COSI_BASE/cache/response
export COSI_RESULTS_ROOT=$COSI_BASE/results

# The script's 29 GB default is sized for a 32 GB laptop; the benchmark
# nodes have ~385 GB.
export COSI_MAX_RESPONSE_GB=${COSI_MAX_RESPONSE_GB:-200}

mkdir -p "$COSI_BASE/cosipy_analysis/test_results/logs"
