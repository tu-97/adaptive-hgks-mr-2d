// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software: you may redistribute it and/or modify it
// under the GNU General Public License, version 3 or any later version.
// This program is distributed WITHOUT ANY WARRANTY; without even the implied
// warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.

// Library headers and the constants shared by every module.
//
// The solver is ONE translation unit: hgks_2d_samurai.cpp includes the module
// headers in dependency order, and every module puts its definitions in the
// unnamed namespace (internal linkage, as in a single source file), so the
// compiler sees and inlines the whole program at once.
//
// Floating point: no fast-math and no FMA contraction (x86-64 baseline ISA),
// so every result depends only on the order of the operations written in the
// code. Keep the arithmetic grouping of every expression when editing.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <xtensor/containers/xfixed.hpp>

#include <samurai/algorithm.hpp>
#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/algorithm/update_fields.hpp>
#include <samurai/algorithm/update_ghost_mr.hpp>
#include <samurai/algorithm/update_periodic.hpp>
#include <samurai/algorithm/update_subdomain.hpp>
#include <samurai/arguments.hpp>
#include <samurai/bc.hpp>
#include <samurai/cell_flag.hpp>
#include <samurai/field.hpp>
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/sfc.hpp>
#include <samurai/load_balancing/weight.hpp>
#include <samurai/mesh_config.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/criteria.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/mr/operators.hpp>
#include <samurai/mr/rel_detail.hpp>
#include <samurai/samurai.hpp>
#include <samurai/subset/node.hpp>

// samurai adds SAMURAI_WITH_MPI as an INTERFACE definition when it was
// installed with MPI, so nothing MPI-specific is compiled in a serial build.
#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
#include <boost/serialization/vector.hpp> // gather of std::vector<...> (the leaf dump)
#endif

#include "gks_kernels_2d.hpp"
#include "hgks_recon_2d.hpp"

// Radius of the interlevel prediction, Eq. (11): 2 = the five-point,
// fifth-order stencil of the paper (CMakeLists.txt sets it explicitly).
#ifndef PRED_RADIUS
#define PRED_RADIUS 2
#endif

namespace
{
constexpr std::size_t DIM = 2;
constexpr std::size_t NC  = 4; // rho, rho u, rho v, E
constexpr int         RAD = 3; // stencil radius of one face footprint, both directions
// Most Gauss points per face (input key gauss_points: 1, 2 or 3). The per-face
// arrays and the face-flux exchange field (NFX) are sized for it.
constexpr int NGAUSS_MAX = 3;
static_assert(sizeof(gks2d::GaussRule::loc) / sizeof(double) == static_cast<std::size_t>(NGAUSS_MAX),
              "gks2d::GaussRule must hold NGAUSS_MAX points");

using hgks2d::ReconVar;
using hgks2d::WenoType;

// face slots of a leaf cell
constexpr int SLOT_XLO = 0;
constexpr int SLOT_XHI = 1;
constexpr int SLOT_YLO = 2;
constexpr int SLOT_YHI = 3;

// Memory index of cell (i, j) in one level of a samurai cell array (reference,
// cells, ...), or -1 when that level does not hold it.
template <class LCA>
inline long long flat_index(const LCA& lca, long long i, long long j)
{
    using vt = typename LCA::interval_t::value_t;
    xt::xtensor_fixed<vt, xt::xshape<DIM>> c;
    c[0]           = static_cast<vt>(i);
    c[1]           = static_cast<vt>(j);
    const auto off = samurai::find(lca, c);
    if (off < 0)
    {
        return -1;
    }
    const auto& rr = lca[0][static_cast<std::size_t>(off)];
    if (i < static_cast<long long>(rr.start) || i >= static_cast<long long>(rr.end))
    {
        return -1;
    }
    return static_cast<long long>(rr.index) + i;
}
} // namespace
