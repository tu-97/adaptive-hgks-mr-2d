#!/usr/bin/env bash
# Fig. 20 runs on one core each, strictly one after another: the figure compares the wall-clock times of different
# runs, so nothing else should run on the node (the paper used one core of an otherwise idle 32-core Hygon C86 7185
# node; all 150 inputs take about 1.5 h there).
# usage: ./run.sh [inputs/NAME.in]      without an argument: every input in inputs/
# HGKS_THREADS changes the thread count; the results stay the same, the wall-clock times are then not the paper's.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# -le 1 ]] || { echo "Usage: ./run.sh [inputs/NAME.in]" >&2; exit 2; }
if [[ $# == 0 ]]; then inputs=(inputs/*.in); else inputs=("inputs/$(basename -- "$1")"); fi
export OMP_NUM_THREADS=${HGKS_THREADS:-1} OMP_PROC_BIND=close OMP_PLACES=cores
mkdir -p out
for input in "${inputs[@]}"; do
    [[ -f $input && $input == *.in ]] || { echo "Missing input: $input" >&2; exit 2; }
    stem=$(basename -- "$input" .in)
    [[ ! -e out/$stem.bin && ! -e out/$stem.json && ! -e out/$stem.log ]] || { echo "Output exists: out/$stem" >&2; exit 1; }
    ../../build/hgks_2d_samurai "$input" > "out/$stem.log" 2> "out/$stem.err"
    echo "Wrote out/$stem.bin, out/$stem.uv, out/$stem.json"
done
