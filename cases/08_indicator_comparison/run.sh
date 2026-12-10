#!/usr/bin/env bash
# Run the inputs of this case with the launcher used for the paper.
# Usage: ./run.sh [inputs/NAME.in]     (no argument: every input of this folder, one after another)
# Every run (Löhner and MR): 32 MPI processes on one node, load balancing every 10 adaptations.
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
        re200_lohner_800_r0.01) ranks=32; threads=1 ;;
        re200_lohner_800_r0.016) ranks=32; threads=1 ;;
        re200_lohner_800_r0.026) ranks=32; threads=1 ;;
        re200_lohner_800_r0.066) ranks=32; threads=1 ;;
        re200_lohner_800_r0.11) ranks=32; threads=1 ;;
        re200_lohner_800_r0.17) ranks=32; threads=1 ;;
        re200_lohner_800_r0.27) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.01) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.016) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.026) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.066) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.11) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.17) ranks=32; threads=1 ;;
        re200_lohner_multivariable_800_r0.27) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.01) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.016) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.026) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.066) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.11) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.17) ranks=32; threads=1 ;;
        re200_lohner_no_buffer_800_r0.27) ranks=32; threads=1 ;;
        re200_mr_800_eps1e-3) ranks=32; threads=1 ;;
        re200_mr_800_eps1e-4) ranks=32; threads=1 ;;
        re200_mr_800_eps3e-4) ranks=32; threads=1 ;;
        re200_mr_800_eps3e-5) ranks=32; threads=1 ;;
        shear_lohner_512_r0.004) ranks=32; threads=1 ;;
        shear_lohner_512_r0.0064) ranks=32; threads=1 ;;
        shear_lohner_512_r0.016) ranks=32; threads=1 ;;
        shear_lohner_512_r0.042) ranks=32; threads=1 ;;
        shear_lohner_512_r0.11) ranks=32; threads=1 ;;
        shear_lohner_512_r0.2) ranks=32; threads=1 ;;
        shear_lohner_512_r0.27) ranks=32; threads=1 ;;
        shear_lohner_512_r0.44) ranks=32; threads=1 ;;
        shear_lohner_512_r0.7) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.004) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.0064) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.01) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.016) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.026) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.042) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.066) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.11) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.2) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.27) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.44) ranks=32; threads=1 ;;
        shear_lohner_multivariable_512_r0.7) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.004) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.0064) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.016) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.042) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.11) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.2) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.27) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.44) ranks=32; threads=1 ;;
        shear_lohner_no_buffer_512_r0.7) ranks=32; threads=1 ;;
        shear_mr_512_eps1e-3) ranks=32; threads=1 ;;
        shear_mr_512_eps1e-4) ranks=32; threads=1 ;;
        shear_mr_512_eps1e-5) ranks=32; threads=1 ;;
        shear_mr_512_eps3e-4) ranks=32; threads=1 ;;
        shear_mr_512_eps3e-5) ranks=32; threads=1 ;;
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
