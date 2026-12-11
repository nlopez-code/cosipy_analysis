#!/bin/bash -l
#SBATCH -p cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J cosi_setup
#SBATCH -o /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/test_results/logs/%x_%j.out
#
# One-time setup check on a compute node:
#   1. internet access from the node
#   2. the data (fetch_data.py if the node has access; otherwise the IRF zip
#      must already have been downloaded on the login node with --no-unzip)
#   3. IRF md5, and the IRF/AEFF dataset shapes
#   4. import cosipy
#   5. the IRF and interface tests
#
#   sbatch pegasus/setup_check.sbatch

source /scratch/guiriecgrp/g24626294/cosi/cosipy_analysis/pegasus/env.sh
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export $v=$SLURM_CPUS_PER_TASK
done

ANALYSIS=$COSI_BASE/cosipy_analysis
IRF_MD5=2a5ab4f227608349f934d219ffebc2f4
IRF_ZIP=$COSI_IRF_PATH.zip
FAILED=0

result() {  # result <name> <exit code>
    if [ "$2" -eq 0 ]; then echo "PASS  $1"; else echo "FAIL  $1"; FAILED=1; fi
}

echo "host $(hostname)  job $SLURM_JOB_ID  $(date -Is)"

# --- 1. Internet ------------------------------------------------------------
ONLINE=0
for url in https://s3.us-west-1.wasabisys.com https://pypi.org; do
    code=$(curl -sS --max-time 20 -o /dev/null -w '%{http_code}' "$url")
    echo "$url -> ${code:-no answer}"
    [ -n "$code" ] && [ "$code" != "000" ] && ONLINE=1
done
echo "compute node internet: $([ $ONLINE -eq 1 ] && echo yes || echo no)"

# --- 2. Data ----------------------------------------------------------------
if [ $ONLINE -eq 1 ]; then
    python "$ANALYSIS/pegasus/fetch_data.py" --skip-background
    result "fetch_data.py" $?
elif [ ! -f "$COSI_IRF_PATH" ]; then
    if [ -f "$IRF_ZIP" ]; then
        (cd "$(dirname "$COSI_IRF_PATH")" && unzip -o "$IRF_ZIP")
        result "unzip IRF" $?
    else
        echo "No internet and no $IRF_ZIP: run fetch_data.py --no-unzip on the login node first."
        result "IRF present" 1
    fi
fi

# --- 3. IRF md5 and shapes ----------------------------------------------------
if [ -f "$COSI_IRF_PATH" ]; then
    echo "IRF size $(stat -c %s "$COSI_IRF_PATH") bytes"
    md5=$(md5sum "$COSI_IRF_PATH" | cut -d' ' -f1)
    echo "IRF md5 $md5"
    [ "$md5" = "$IRF_MD5" ]
    result "IRF md5" $?

    python -I - "$COSI_IRF_PATH" <<'EOF'
import sys
import h5py

expected = (768, 15, 18, 19, 17, 18)
with_flow = tuple(n + 2 for n in expected)
irf_shapes = []

with h5py.File(sys.argv[1], "r") as f:
    for group in ("IRF", "AEFF"):
        if group not in f:
            print(f"missing group {group}")
            sys.exit(1)

        def show(name, obj, group=group):
            if isinstance(obj, h5py.Dataset):
                print(f"{group}/{name}: {obj.shape} {obj.dtype}")
                if group == "IRF":
                    irf_shapes.append(obj.shape)

        f[group].visititems(show)

ok = expected in irf_shapes or with_flow in irf_shapes
print(f"IRF contents shape {'found' if ok else 'NOT found'}: {expected} (or {with_flow} with flow bins)")
sys.exit(0 if ok else 1)
EOF
    result "IRF/AEFF shapes" $?
else
    result "IRF present" 1
fi

# --- 4. import cosipy ---------------------------------------------------------
python -c "import cosipy; print('cosipy from', cosipy.__file__)"
result "import cosipy" $?

# --- 5. Tests -------------------------------------------------------------------
# The MPI interface tests exist on the unbinned-mpi branch; without mpiexec
# they run the ranks as threads.
MPI_TESTS=tests/interfaces/test_unbinned_image_data_interface_mpi.py
(cd "$COSIPY_ROOT" && pytest -q \
    tests/interfaces/test_unbinned_image_data_interface_mono.py \
    $([ -f "$COSIPY_ROOT/$MPI_TESTS" ] && echo "$MPI_TESTS") \
    tests/response/test_relative_irf_hist.py)
result "pytest" $?

echo "$(date -Is) setup check $([ $FAILED -eq 0 ] && echo PASSED || echo FAILED)"
exit $FAILED
