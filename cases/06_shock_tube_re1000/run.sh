#!/usr/bin/env bash
# Run the inputs of this case with the launcher used for the paper.
# Usage: ./run.sh [inputs/NAME.in]     (no argument: every input of this folder, one after another)
# *_omp32: 32 OpenMP threads (speedup of Sect. 4.3); *_mpi32: 32 MPI processes on one node with load balancing
# (indicator comparison); uniform_1600_mpi64: 64 MPI processes (two nodes).
# HGKS_THREADS overrides the OpenMP thread count (results do not depend on it).
# MPI runs need the MPI build in ../../build_mpi; HGKS_MPIRUN replaces "mpirun" (e.g. "srun").
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# -le 1 ]] || { echo "Usage: ./run.sh [inputs/NAME.in]" >&2; exit 2; }
if [[ $# == 0 ]]; then inputs=(inputs/*.in); else inputs=("inputs/$(basename -- "$1")"); fi
for input in "${inputs[@]}"; do
    [[ -f $input && $input == *.in ]] || { echo "Missing input: $input" >&2; exit 2; }
    stem=$(basename -- "$input" .in)
    case "$stem" in
        lohner_1600_r0.026_mpi32) ranks=32; threads=1 ;;
        lohner_1600_r0.066_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.016_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.01_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.026_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.066_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.11_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.17_mpi32) ranks=32; threads=1 ;;
        lohner_800_r0.27_mpi32) ranks=32; threads=1 ;;
        mr_1600_eps1e-3_mpi32) ranks=32; threads=1 ;;
        mr_1600_eps1e-4_mpi32) ranks=32; threads=1 ;;
        mr_1600_eps1e-5_mpi32) ranks=32; threads=1 ;;
        mr_1600_eps3e-4_mpi32) ranks=32; threads=1 ;;
        mr_1600_eps3e-5_mpi32) ranks=32; threads=1 ;;
        mr_800_eps1e-3_mpi32) ranks=32; threads=1 ;;
        mr_800_eps1e-4_mpi32) ranks=32; threads=1 ;;
        mr_800_eps1e-4_omp32) ranks=0; threads=32 ;;
        mr_800_eps3e-4_mpi32) ranks=32; threads=1 ;;
        mr_800_eps3e-5_mpi32) ranks=32; threads=1 ;;
        uniform_1600_mpi64) ranks=64; threads=1 ;;
        uniform_800_omp32) ranks=0; threads=32 ;;
        quick) ranks=0; threads=32 ;;
        *) echo "No launcher recorded for $input; add it to run.sh" >&2; exit 2 ;;
    esac
    mkdir -p out
    [[ ! -e out/$stem.bin && ! -e out/$stem.json && ! -e out/$stem.log ]] || { echo "Output exists: out/$stem" >&2; exit 1; }
    if (( ranks > 0 )); then
        export OMP_NUM_THREADS=1
        unset OMP_PROC_BIND OMP_PLACES
        if [[ -n ${HGKS_MPIRUN:-} ]]; then
            $HGKS_MPIRUN -n "$ranks" ../../build_mpi/hgks_2d_samurai "$input" > "out/$stem.log" 2> "out/$stem.err"
        else
            mpirun -np "$ranks" --bind-to core ../../build_mpi/hgks_2d_samurai "$input" > "out/$stem.log" 2> "out/$stem.err"
        fi
    else
        export OMP_NUM_THREADS=${HGKS_THREADS:-$threads} OMP_PROC_BIND=close OMP_PLACES=cores
        ../../build/hgks_2d_samurai "$input" > "out/$stem.log" 2> "out/$stem.err"
    fi
    echo "Wrote out/$stem.bin, out/$stem.uv, out/$stem.json"
done
