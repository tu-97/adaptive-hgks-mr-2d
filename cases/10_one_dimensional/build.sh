#!/usr/bin/env bash
# Build the four 1-D binaries into ./build:
#   hgks_1d_samurai (3-point), hgks_1d_samurai_r2 (5-point), reactive_euler_1d, reactive_euler_1d_r2
# usage: [BUILD_DIR=build] SAMURAI_PREFIX=/path/to/patched/samurai/install ./build.sh
# (create the prefix with ./install_samurai_1d.sh PREFIX; needs GNU C++20, OpenMP, CMake >= 3.16)
# Paper build: GNU 15.3, Release, -DSAMURAI_WITH_OPENMP=ON, -isystem <prefix>/include.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
P=${SAMURAI_PREFIX:?set SAMURAI_PREFIX}
gen=(); command -v ninja >/dev/null && gen=(-G Ninja)
B=${BUILD_DIR:-build}
cmake -S . -B "$B" "${gen[@]}" -DCMAKE_BUILD_TYPE=Release \
  -Dsamurai_DIR="$P/share/samurai" -DSAMURAI_WITH_OPENMP=ON \
  -DSAMURAI_INCLUDE_HINT="$P/include" -DCMAKE_CXX_FLAGS="-isystem $P/include" \
  -DCMAKE_PREFIX_PATH="$P;${CMAKE_PREFIX_PATH:-}"
cmake --build "$B" -j "${BUILD_JOBS:-8}" --target hgks_1d_samurai hgks_1d_samurai_r2 reactive_euler_1d reactive_euler_1d_r2
