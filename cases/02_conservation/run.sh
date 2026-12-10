#!/usr/bin/env bash
# Run the inputs of this case with the launcher used for the paper.
# Usage: ./run.sh [inputs/NAME.in]     (no argument: every input of this folder, one after another)
# Every run: 32 OpenMP threads on one node.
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
        shock_tube_correction0_400) ranks=0; threads=32 ;;
        shock_tube_correction1_400) ranks=0; threads=32 ;;
        shock_tube_correction2_400) ranks=0; threads=32 ;;
        shock_tube_correction3_400) ranks=0; threads=32 ;;
        shock_tube_correction4_400) ranks=0; threads=32 ;;
        shock_tube_uniform_400) ranks=0; threads=32 ;;
        transport_correction0_160) ranks=0; threads=32 ;;
        transport_correction0_20) ranks=0; threads=32 ;;
        transport_correction0_40) ranks=0; threads=32 ;;
        transport_correction0_80) ranks=0; threads=32 ;;
        transport_correction1_160) ranks=0; threads=32 ;;
        transport_correction1_20) ranks=0; threads=32 ;;
        transport_correction1_40) ranks=0; threads=32 ;;
        transport_correction1_80) ranks=0; threads=32 ;;
        transport_correction2_160) ranks=0; threads=32 ;;
        transport_correction2_20) ranks=0; threads=32 ;;
        transport_correction2_40) ranks=0; threads=32 ;;
        transport_correction2_80) ranks=0; threads=32 ;;
        transport_correction3_160) ranks=0; threads=32 ;;
        transport_correction3_20) ranks=0; threads=32 ;;
        transport_correction3_40) ranks=0; threads=32 ;;
        transport_correction3_80) ranks=0; threads=32 ;;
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
