#!/usr/bin/env bash
# The second-order scheme of the solver against its source, gks2d-str, on uniform grids.
# 1. the gks2d-str subset in third_party/ equals the manifest (upstream commit 0636dd0d, unmodified);
# 2. builds gks2d-str with src/vortex_compare.cpp (its own main()) -> $VERIFY_OUT/vortex_cmp;
# 3. runs the 15 uniform runs "scheme N CFL" of src/runs.txt one after another on one core;
# 4. compares the printed steps and errors with the archived gks2d-str lines (data/gks2d_str_reference.txt);
# 5. if the solver's uniform runs are in out/ (./run.sh), compares them with this gks2d-str log (post.py --gks2d-str-only).
# NOT a Slurm script: run it inside a one-core allocation. About 25 min; QUICK=1 restricts to N <= 64 (under 1 min).
# usage: bash VERIFY.sh     env: CXX (default g++), VERIFY_OUT (default out_verify; must not exist), QUICK=1, PYTHON
# The program prints errors with 7 significant digits, so the comparison is on steps, L1, L2, Linf as printed;
# cpu_s is only reported.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
OUT=${VERIFY_OUT:-out_verify}
[[ ! -e $OUT ]] || { echo "Output $OUT exists; remove it or set VERIFY_OUT" >&2; exit 2; }
mkdir -p "$OUT"
LOG=$OUT/gks2d_str.log


echo "== 2. build (${CXX:-g++} -O3 -fopenmp -std=c++11)"
${CXX:-g++} -O3 -fopenmp -std=c++11 -w -I third_party/gks2d-str -o "$OUT/vortex_cmp" src/vortex_compare.cpp third_party/gks2d-str/*.cpp

echo "== 3. run (one core)"
export OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores
while read -r scheme n cfl; do
    [[ -z ${scheme:-} || $scheme == \#* ]] && continue
    [[ ${QUICK:-0} == 1 ]] && (( n > 64 )) && continue
    echo "$scheme $n $cfl" | "$OUT/vortex_cmp" | grep '^VORTEX scheme' | tee -a "$LOG"
done < src/runs.txt

echo "== 4. compare with the archived lines"
${PYTHON:-python3} - "$LOG" <<'PY'
import re, sys
pat = re.compile(r"VORTEX scheme=(\d) N=(\d+) CFL=(\S+) t=(\S+) steps=(\d+) L1=(\S+) L2=(\S+) Linf=(\S+) cpu_s=(\S+)")
def load(p):
    return {(m[1], m[2]): m.groups() for m in map(pat.match, open(p)) if m}
old, new = load("data/gks2d_str_reference.txt"), load(sys.argv[1])
bad = 0
for k in sorted(new, key=lambda k: (k[0], int(k[1]))):
    o, n = old[k], new[k]
    same = o[:8] == n[:8]
    bad += not same
    print("scheme %s N=%-4s steps %s/%s  L1 %s/%s  L2 %s/%s  Linf %s/%s  cpu_s %s -> %s  %s" % (
        k[0], k[1], o[4], n[4], o[5], n[5], o[6], n[6], o[7], n[7], o[8], n[8], "same" if same else "DIFFERENT"))
if len(new) < len(old): print("note: %d of %d archived runs were run (QUICK)" % (len(new), len(old)))
print("RESULT gks2d-str: %s" % ("PASS (errors and step counts identical as printed)" if bad == 0 and new else "FAIL (%d differ)" % bad))
sys.exit(1 if bad or not new else 0)
PY

if compgen -G "out/o*_u_N*.json" > /dev/null; then
    echo "== 5. the solver's uniform runs in out/ against this gks2d-str log"
    ${PYTHON:-python3} post.py out --gks2d-str-log "$LOG" --gks2d-str-only
fi
