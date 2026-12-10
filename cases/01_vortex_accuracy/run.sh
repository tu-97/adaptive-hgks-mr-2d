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
        smooth_gauss2_cfl0.25_twolevel_160) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_twolevel_20) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_twolevel_320) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_twolevel_40) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_twolevel_80) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_uniform_160) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_uniform_20) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_uniform_320) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_uniform_40) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_uniform_640) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.25_uniform_80) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_twolevel_160) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_twolevel_20) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_twolevel_320) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_twolevel_40) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_twolevel_640) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_twolevel_80) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_uniform_160) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_uniform_20) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_uniform_320) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_uniform_40) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_uniform_640) ranks=0; threads=32 ;;
        smooth_gauss2_cfl0.5_uniform_80) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_twolevel_160) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_twolevel_20) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_twolevel_320) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_twolevel_40) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_twolevel_640) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_twolevel_80) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_uniform_160) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_uniform_20) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_uniform_320) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_uniform_40) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_uniform_640) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.25_uniform_80) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_twolevel_160) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_twolevel_20) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_twolevel_320) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_twolevel_40) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_twolevel_80) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_uniform_160) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_uniform_20) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_uniform_320) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_uniform_40) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_uniform_640) ranks=0; threads=32 ;;
        smooth_gauss3_cfl0.5_uniform_80) ranks=0; threads=32 ;;
        transport_series1_160) ranks=0; threads=32 ;;
        transport_series1_320) ranks=0; threads=32 ;;
        transport_series1_40) ranks=0; threads=32 ;;
        transport_series1_80) ranks=0; threads=32 ;;
        transport_series2_160) ranks=0; threads=32 ;;
        transport_series2_320) ranks=0; threads=32 ;;
        transport_series2_40) ranks=0; threads=32 ;;
        transport_series2_80) ranks=0; threads=32 ;;
        transport_series3_160) ranks=0; threads=32 ;;
        transport_series3_320) ranks=0; threads=32 ;;
        transport_series3_40) ranks=0; threads=32 ;;
        transport_series3_80) ranks=0; threads=32 ;;
        transport_uniform_160) ranks=0; threads=32 ;;
        transport_uniform_320) ranks=0; threads=32 ;;
        transport_uniform_40) ranks=0; threads=32 ;;
        transport_uniform_80) ranks=0; threads=32 ;;
        vortex_prod-cc_uniform_160) ranks=0; threads=32 ;;
        vortex_prod-cc_uniform_320) ranks=0; threads=32 ;;
        vortex_prod-cc_uniform_80) ranks=0; threads=32 ;;
        vortex_prod_mr_160_eps3.125e-05) ranks=0; threads=32 ;;
        vortex_prod_mr_320_eps9.765625e-07) ranks=0; threads=32 ;;
        vortex_prod_mr_640_eps3.0517578125e-08) ranks=0; threads=32 ;;
        vortex_prod_mr_80_eps0.001) ranks=0; threads=32 ;;
        vortex_prod_uniform_160) ranks=0; threads=32 ;;
        vortex_prod_uniform_320) ranks=0; threads=32 ;;
        vortex_prod_uniform_640) ranks=0; threads=32 ;;
        vortex_prod_uniform_80) ranks=0; threads=32 ;;
        vortex_smooth_mr_160_eps3.125e-05) ranks=0; threads=32 ;;
        vortex_smooth_mr_320_eps9.765625e-07) ranks=0; threads=32 ;;
        vortex_smooth_mr_640_eps3.0517578125e-08) ranks=0; threads=32 ;;
        vortex_smooth_mr_80_eps0.001) ranks=0; threads=32 ;;
        vortex_smooth_uniform_160) ranks=0; threads=32 ;;
        vortex_smooth_uniform_320) ranks=0; threads=32 ;;
        vortex_smooth_uniform_640) ranks=0; threads=32 ;;
        vortex_smooth_uniform_80) ranks=0; threads=32 ;;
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
