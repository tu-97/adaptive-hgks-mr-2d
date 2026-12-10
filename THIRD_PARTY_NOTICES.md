# Third-party notices

## Gas-kinetic kernel

Ported from gks2d-str (X. Ji), commit `0636dd0d` of
https://github.com/rainbow-wy/GKS_limiter, directory `gks2d-str/code`

Original notice:

> Copyright (c) 2022 jixingxing1234
> (email: xjiad@connect.ust.hk)
> (Institution and department: Xi'an Jiaotong Univeristy, School of Aerospace)

Author credit: X. Ji. The original code is GPL-3.0. The GPL version 3 license
text is reproduced in `LICENSE`; the release source headers specify version 3
or later. Algorithm references are retained beside the corresponding routines.

## samurai

Mesh and multiresolution operators: samurai main-branch commit `7fa7237e`
(version string 0.33.0, 20 commits after the `v0.33.0` tag),
https://github.com/hpc-maths/samurai. Copyright belongs to the samurai authors;
see the upstream source's copyright headers and author list. samurai is a
separately installed dependency under BSD-3-Clause. The distributed patch
modifies its prediction/ghost support; retain the upstream notices when
redistributing the patched library. The installation script checks out the
complete upstream repository, including its notices.

BSD-3-Clause terms:

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## gks2d-str as a comparison code (case 11)

`cases/11_second_order_vortex/third_party/gks2d-str/` redistributes, unmodified, the
following files of gks2d-str, commit `0636dd0da6ebdb28fd24a84f7c731f8fea6fc70b`
(https://github.com/rainbow-wy/GKS_limiter, directory `gks2d-str/code`):
`fvm_gks2d`, `fvm_gks1d`, `gks_basic`, `function`, `output`, `interface_1d_limiter`
(`.h` and `.cpp`) and the headers `subcell_1d_data.h`, `subcell_1d_tools.h`, together
with the repository's `LICENSE` (GPL-3.0; copyright 2022 jixingxing1234, X. Ji,
Xi'an Jiaotong University).
Our added file `cases/11_second_order_vortex/src/vortex_compare.cpp` links against it
and is distributed under the same GPL-3.0 terms. Cite Ji et al., J. Comput. Phys. 356
(2018) 150-173 and Ji and Xu, Commun. Comput. Phys. 28 (2020) 539-590, as the
upstream README asks.

## samurai patch for the one-dimensional cases (case 10)

`cases/10_one_dimensional/patches/samurai-pe8.patch` raises the polynomial-extrapolation
stencil limit of samurai 7fa7237e from 6 to 8 cells (one added branch, 10 lines in
`include/samurai/bc/polynomial_extrapolation.hpp`). The WENO5-ZI solver of that case
instantiates this boundary type. The same BSD-3-Clause notice applies as for the other
samurai patch above.
