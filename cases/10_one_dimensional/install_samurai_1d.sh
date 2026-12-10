#!/usr/bin/env bash
# Usage: install_samurai_1d.sh PREFIX [cmake args...]
# samurai 7fa7237e + the package patch (prediction radius 2) + samurai-pe8.patch
# (polynomial extrapolation with 8 cells, used by the WENO solver's Outflow<8> boundary
# type, which is compiled even though the accuracy case is periodic).
# Same as ../../patches/install_samurai.sh plus the second patch; dependencies via CMAKE_PREFIX_PATH.
set -euo pipefail
prefix=${1:?usage: install_samurai_1d.sh PREFIX [cmake arguments]}; shift
prefix=$(realpath -m "$prefix")
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=${SAMURAI_WORK_DIR:-"$PWD/samurai-install-work-1d"}
[[ ! -e $work ]] || { echo "Refusing to overwrite $work" >&2; exit 1; }
mkdir -p "$work"
git clone https://github.com/hpc-maths/samurai.git "$work/source"
git -C "$work/source" checkout --detach 7fa7237e
patch --batch --forward -d "$work/source" -p1 < "$here/../../patches/samurai-0.33.0-p5.patch"
patch --batch --forward -d "$work/source" -p1 < "$here/patches/samurai-pe8.patch"
cmake -S "$work/source" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_DEMOS=OFF -DBUILD_TESTS=OFF -DBUILD_TESTING=OFF \
  -DWITH_OPENMP=ON -DSAMURAI_WITH_OPENMP=ON -DCMAKE_INSTALL_PREFIX="$prefix" "$@"
cmake --build "$work/build" --parallel "${BUILD_JOBS:-4}"
cmake --install "$work/build"
