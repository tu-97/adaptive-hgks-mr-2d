#!/usr/bin/env bash
# Build the 1-D solvers from this package, run the 36 runs of Fig. 4b, c and compare with the outputs of
# the paper runs in data/archived. One core is enough (about 10 min with compilation).
#   usage:  bash VERIFY.sh
#   env:    SAMURAI_PREFIX  samurai 7fa7237e with patches/samurai-0.33.0-p5.patch (package root) and
#                           patches/samurai-pe8.patch (this folder) applied
#           FROM_SOURCE=1   build that prefix first with install_samurai_1d.sh (default prefix deps/samurai;
#                           needs network access and the dependencies on CMAKE_PREFIX_PATH)
#           CONDA_ENV       optional conda environment with the compiler (the paper used GNU 15.3)
#           VERIFY_OUT      output directory (default out_verify; must not exist)
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
HERE=$PWD
CONDA_ENV=${CONDA_ENV:-}
if [[ -n $CONDA_ENV && -d $CONDA_ENV && -f $HOME/miniconda3/etc/profile.d/conda.sh ]]; then
  module purge 2>/dev/null || true
  unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH LIBRARY_PATH LD_LIBRARY_PATH INCLUDE
  source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate "$CONDA_ENV"
  export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
  export CMAKE_PREFIX_PATH="$CONDA_PREFIX${CMAKE_PREFIX_PATH:+;$CMAKE_PREFIX_PATH}"
fi
export OMP_NUM_THREADS=1
OUT=${VERIFY_OUT:-out_verify}
[[ ! -e $OUT ]] || { echo "Output directory $OUT exists; remove it or set VERIFY_OUT" >&2; exit 2; }

echo "== 1. samurai prefix"
if [[ ${FROM_SOURCE:-0} == 1 ]]; then
  export SAMURAI_PREFIX=${SAMURAI_PREFIX:-$HERE/deps/samurai}
  bash install_samurai_1d.sh "$SAMURAI_PREFIX" -DWITH_MPI=OFF
fi
export SAMURAI_PREFIX=${SAMURAI_PREFIX:?set SAMURAI_PREFIX or FROM_SOURCE=1}
echo "SAMURAI_PREFIX=$SAMURAI_PREFIX"
grep -q "max_stencil_size_implemented_PE = 8" "$SAMURAI_PREFIX/include/samurai/bc/polynomial_extrapolation.hpp" \
  || { echo "FAIL: samurai prefix lacks samurai-pe8.patch" >&2; exit 1; }
grep -q "prediction_stencil_radius <= 2" "$SAMURAI_PREFIX/include/samurai/algorithm/update_outer_ghost.hpp" \
  || { echo "FAIL: samurai prefix lacks the radius-2 patch" >&2; exit 1; }

echo "== 2. build"
BUILD_DIR=build_verify bash build.sh > build_verify.log 2>&1 || { tail -30 build_verify.log; echo "FAIL: build (see build_verify.log)"; exit 1; }

echo "== 3. run (36 runs)"
BUILD_DIR=build_verify bash run.sh "$OUT"

echo "== 4. compare with data/archived (whole JSON, timing keys excluded)"
${PYTHON:-python3} - "$OUT" <<'PY'
import glob, json, math, os, sys
new = sys.argv[1]
def load(p):
    t = open(p).read()
    for a, b in ((": nan", ": NaN"), (": -nan", ": -NaN"), (": inf", ": Infinity"), (": -inf", ": -Infinity")):
        t = t.replace(a, b)
    d = json.loads(t)
    return {k: v for k, v in d.items() if "wall" not in k and "Mcups" not in k}
files = sorted(os.path.basename(p) for p in glob.glob("data/archived/*.json"))
nid = nbit = 0; worst = 0.0; nonnum = False
for f in files:
    p = os.path.join(new, f)
    if not os.path.exists(p):
        print("MISSING", f); nbit += 1; continue
    a, b = load("data/archived/" + f), load(p)
    if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True):
        nid += 1; continue
    nbit += 1
    for k in a:
        va, vb = a[k], b.get(k)
        if va != vb and not (isinstance(va, float) and isinstance(vb, float) and math.isnan(va) and math.isnan(vb)):
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va != 0:
                rel = abs(va - vb) / abs(va); worst = max(worst, rel)
                print("DIFF %s %s: archived %r new %r (rel %.2e)" % (f, k, va, vb, rel))
            else:
                nonnum = True
                print("DIFF %s %s: archived %r new %r" % (f, k, va, vb))
print("%d of %d runs bitwise identical in all non-timing keys; %d differ" % (nid, len(files), nbit))
if nbit == 0:
    print("RESULT 10_one_dimensional: PASS (bitwise)")
elif worst < 1e-10 and not nonnum:
    print("RESULT 10_one_dimensional: differences below 1e-10 relative (worst %.2e): PASS to 10 digits, NOT bitwise" % worst)
else:
    print("RESULT 10_one_dimensional: FAIL (worst relative difference %.2e)" % worst); sys.exit(1)
PY
echo "== 5. figure from the new runs"
${PYTHON:-python3} post.py "$OUT"
