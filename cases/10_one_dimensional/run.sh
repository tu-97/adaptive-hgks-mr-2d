#!/usr/bin/env bash
# Fig. 4b, c runs: 36 serial runs, one thread, outputs out/<arm>_<r1|r2>_<uni|two>_L<l>.{json,log}
# usage: ./run.sh [OUTDIR]   (default out; refuses to overwrite). Total: a few minutes on one core.
# arms: gks  = hgks_1d_samurai   (CFL 0.5, default)       -> panel b
#       wlow = reactive_euler_1d (WENO5-ZI+HLLC, CFL 0.05) -> panel c
# r1 = three-point prediction, r2 = five-point prediction. uni: levels 4..8; two: coarse level L, fine L+1, L = 4..7.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
OUT=${1:-out}; B=${BUILD_DIR:-build}
[[ ! -e $OUT ]] || { echo "Output directory exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"
export OMP_NUM_THREADS=1
declare -A H=([r1]=$B/hgks_1d_samurai [r2]=$B/hgks_1d_samurai_r2)
declare -A W=([r1]=$B/reactive_euler_1d [r2]=$B/reactive_euler_1d_r2)
for r in r1 r2; do
  for L in 4 5 6 7 8; do
    "${H[$r]}" --case accuracy --level $L --metrics-file "$OUT/gks_${r}_uni_L$L.json" > "$OUT/gks_${r}_uni_L$L.log" 2>&1
    "${W[$r]}" --case accuracy_sine --arm weno --cfl 0.05 --uniform 1 --min-level $L --max-level $L \
      --metrics-file "$OUT/wlow_${r}_uni_L$L.json" > "$OUT/wlow_${r}_uni_L$L.log" 2>&1
  done
  for L in 4 5 6 7; do
    M=$((L+1))
    "${H[$r]}" --case accuracy --level $L --two-level 1 --out-csv "$OUT/gks_${r}_two_L$L.csv" \
      --metrics-file "$OUT/gks_${r}_two_L$L.json" > "$OUT/gks_${r}_two_L$L.log" 2>&1
    "${W[$r]}" --case accuracy_sine --arm weno --cfl 0.05 --static-two-level 1 --min-level $L --max-level $M \
      --metrics-file "$OUT/wlow_${r}_two_L$L.json" > "$OUT/wlow_${r}_two_L$L.log" 2>&1
  done
done
echo "Wrote $OUT (72+ files). Next: python3 post.py $OUT"
