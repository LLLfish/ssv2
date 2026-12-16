# Source from the repository root after activating the desired Python environment.
export PE_DDA_ROOT="${PE_DDA_ROOT:-$PWD}"
export PE_G14_WEIGHTS="${PE_G14_WEIGHTS:-$PWD/PE-Core-G14-448.pt}"
export PYTHONPATH="$PWD/src:$PWD:$PE_DDA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
