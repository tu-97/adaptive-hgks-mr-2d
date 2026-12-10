// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Boundary conditions of the non-periodic cases.
//
// samurai fills the side ghosts of a level through the boundary conditions
// below (Outflow, Wall, DmrBc), but only next to leaves of that level and never
// the diagonal corner blocks. Two solver fills complete them:
// * fix_corner_ghosts: the 3x3 corner blocks, after every ghost update;
// * fill_bdry_ghosts_bc: the whole outer band, every ghost layer of every level
//   (stage_mode 0: before the Harten detail or the Löhner indicator is
//   evaluated; stage_mode 1: before each flux evaluation, side ghosts only).
// All three use the same side rules, composed at the corners.

#pragma once

#include "case_setup.hpp"

namespace
{
template <std::size_t StencilSize, class Field>
struct OutflowImpl : public samurai::Bc<Field>
{
    INIT_BC(OutflowImpl, StencilSize)

    apply_function_t get_apply_function(constant_stencil_size_t, const direction_t&) const override
    {
        return [](Field& u, const stencil_cells_t& cells, const value_t&)
        {
            static constexpr std::size_t ghost0 = StencilSize / 2;
            for (std::size_t i = ghost0; i < StencilSize; ++i)
            {
                u[cells[i]] = u[cells[ghost0 - 1]];
            }
        };
    }
};

template <std::size_t StencilSize = 6>
struct Outflow
{
    template <class Field>
    using impl_t = OutflowImpl<StencilSize, Field>;
};

// ----------------------------------------------------------------------------
// Wall boundary: mirror the interior cells into the ghost layers.
//
// ghost[m] <- interior[ghost0 - 1 - m] with the momentum sign flipped
//
// NO-SLIP ADIABATIC (all sides except the top): both momentum components are
// negated, so the reconstruction sees u = v = 0 at the wall, while density and
// total energy are mirrored unchanged -- with the momenta cancelling, the
// internal energy and hence the temperature have zero normal gradient, which
// is what "adiabatic" means.
//
// SYMMETRY (the top side y = ymax): only the NORMAL momentum is negated, the
// tangential one is mirrored unchanged, so the plane behaves as a frictionless
// mid-plane. The viscous shock tube is computed on the lower half of the tube
// with exactly this condition on top.
//
// The side is read off the outward direction handed to get_apply_function:
// d = (0, +1) is the top, everything else is a solid wall.
template <std::size_t StencilSize, class Field>
struct WallImpl : public samurai::Bc<Field>
{
    INIT_BC(WallImpl, StencilSize)

    apply_function_t get_apply_function(constant_stencil_size_t, const direction_t& d) const override
    {
        const bool symmetry_top = (d[0] == 0 && d[1] > 0);
        // The mirror is written as an element-wise product with a sign vector
        // rather than by indexing single components of the field view, because
        // a whole-vector assignment is the only field access this file's other
        // boundary condition uses and the only one guaranteed by the samurai
        // version pinned here.
        return [symmetry_top](Field& u, const stencil_cells_t& cells, const value_t&)
        {
            static constexpr std::size_t ghost0 = StencilSize / 2;
            using vt = typename Field::value_type;
            xt::xtensor_fixed<vt, xt::xshape<NC>> sgn;
            sgn.fill(static_cast<vt>(1));
            sgn(2) = static_cast<vt>(-1);                            // normal (y) momentum always flips
            if (!symmetry_top)
            {
                sgn(1) = static_cast<vt>(-1);                        // no-slip also flips the tangential one
            }
            for (std::size_t m = 0; m < ghost0; ++m)
            {
                u[cells[ghost0 + m]] = sgn * u[cells[ghost0 - 1 - m]];
            }
        };
    }
};

template <std::size_t StencilSize = 6>
struct Wall
{
    template <class Field>
    using impl_t = WallImpl<StencilSize, Field>;
};

// ----------------------------------------------------------------------------
// Double Mach reflection boundary set (case = dmr), one condition dispatching
// on the side (as RampBottom of the WENO driver euler_2d_vortex_p5.cpp:272):
// left (d = (-1,0)): post-shock state in every ghost layer;
// right (d = (+1,0)): zero gradient (first interior cell, as OutflowImpl);
// bottom(d = (0,-1)): post-shock state where the boundary cell's centre is at
// x < 1/6, else a REFLECTING (inviscid slip) wall: mirror with only
//          the normal momentum rho v negated;
// top (d = (0,+1)): the exact incident shock at dmr::bc_time, x_s taken on
// y = 1, compared with each ghost's centre x.
// fill_bdry_ghosts_bc / fix_corner_ghosts use dmr_ghost_value, the same rules.
template <std::size_t StencilSize, class Field>
struct DmrBcImpl : public samurai::Bc<Field>
{
    INIT_BC(DmrBcImpl, StencilSize)

    apply_function_t get_apply_function(constant_stencil_size_t, const direction_t& d) const override
    {
        const int side = (d[0] < 0) ? 0 : ((d[0] > 0) ? 1 : ((d[1] < 0) ? 2 : 3));
        return [side](Field& u, const stencil_cells_t& cells, const value_t&)
        {
            static constexpr std::size_t ghost0 = StencilSize / 2;
            using vt = typename Field::value_type;
            xt::xtensor_fixed<vt, xt::xshape<NC>> post, pre, sgn;
            for (std::size_t c = 0; c < NC; ++c)
            {
                post(c) = static_cast<vt>(dmr::post[c]);
                pre(c)  = static_cast<vt>(dmr::pre[c]);
                sgn(c)  = static_cast<vt>(1);
            }
            sgn(2) = static_cast<vt>(-1);
            if (side == 0 || (side == 2 && cells[ghost0 - 1].center(0) < dmr::X0))
            {
                for (std::size_t i = ghost0; i < StencilSize; ++i)
                {
                    u[cells[i]] = post;
                }
            }
            else if (side == 1)
            {
                for (std::size_t i = ghost0; i < StencilSize; ++i)
                {
                    u[cells[i]] = u[cells[ghost0 - 1]];
                }
            }
            else if (side == 2)
            {
                for (std::size_t m = 0; m < ghost0; ++m)
                {
                    u[cells[ghost0 + m]] = sgn * u[cells[ghost0 - 1 - m]];
                }
            }
            else
            {
                for (std::size_t i = ghost0; i < StencilSize; ++i)
                {
                    const bool behind = cells[i].center(0) < dmr::shock_x(1.0, dmr::bc_time);
                    u[cells[i]]       = behind ? post : pre;
                }
            }
        };
    }
};

template <std::size_t StencilSize = 6>
struct DmrBc
{
    template <class Field>
    using impl_t = DmrBcImpl<StencilSize, Field>;
};

// The same rules for an arbitrary ghost (gi, gj) of `level` (Nx x Ny interior
// cells of size h, domain origin (0,0)), including the four corner blocks,
// which samurai never fills: the x rule is applied first (left = post-shock;
// right = copy of column Nx-1), then the y rule on the resulting column
// (bottom: post-shock for x < 1/6, slip mirror beyond; top: exact shock foot
// on y = 1 against the ghost's own centre x, as euler_2d_vortex_p5.cpp:541). Returns false when a needed interior source is absent.
template <class CellPtr>
bool dmr_ghost_value(CellPtr&& cell_ptr, std::size_t level, long long gi, long long gj, long long Nx, long long Ny, double h,
                     double v[NC])
{
    const bool xlo = (gi < 0), xhi = (gi >= Nx);
    const bool ylo = (gj < 0), yhi = (gj >= Ny);
    if (xlo)
    {
        for (std::size_t c = 0; c < NC; ++c)
        {
            v[c] = dmr::post[c];
        }
        return true;
    }
    const long long ci = xhi ? (Nx - 1) : gi;
    const double    xc = (static_cast<double>(ci) + 0.5) * h;
    if (yhi)
    {
        const double  xg = (static_cast<double>(gi) + 0.5) * h; // the ghost's own x (top-right corner as the WENO driver)
        const double* s  = (xg < dmr::shock_x(1.0, dmr::bc_time)) ? dmr::post : dmr::pre;
        for (std::size_t c = 0; c < NC; ++c)
        {
            v[c] = s[c];
        }
        return true;
    }
    if (ylo && xc < dmr::X0)
    {
        for (std::size_t c = 0; c < NC; ++c)
        {
            v[c] = dmr::post[c];
        }
        return true;
    }
    const long long sj  = ylo ? (-gj - 1) : gj; // mirror row, or the ghost's own row (right side only)
    const double*   src = cell_ptr(level, ci, sj);
    if (src == nullptr)
    {
        return false;
    }
    for (std::size_t c = 0; c < NC; ++c)
    {
        v[c] = src[c];
    }
    if (ylo)
    {
        v[2] = -v[2];
    }
    return true;
}

// Corner ghosts of a non-periodic run, written after every ghost update.
// samurai fills no diagonal ghost (no boundary condition asks for a diagonal
// direction), but the face footprint reads them. As in the uniform reference
// solver (x ghosts first, then y ghosts over the whole column range), the 3x3
// block at each corner carries the corner interior cell, with the momentum
// signs of the two side rules composed: no-slip + no-slip gives a plain copy,
// no-slip + symmetry (the two top corners of the shock tube, `wall`) gives
// (-rho u, +rho v). The double Mach reflection composes its own side rules.
template <class Field>
void fix_corner_ghosts(Field& f, double Lx, double Ly, unsigned long long& n_fixed, bool wall = false)
{
    using mesh_t     = typename Field::mesh_t;
    using mesh_id_t  = typename mesh_t::mesh_id_t;

    const auto& mesh = f.mesh();
    double*     fd   = f.data();

    auto cell_ptr = [&](std::size_t level, long long i, long long j) -> double*
    {
        const long long k = flat_index(mesh[mesh_id_t::reference][level], i, j);
        return (k < 0) ? nullptr : fd + static_cast<std::size_t>(k) * NC;
    };

    for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
    {
        const double    h  = mesh.cell_length(level);
        const long long Nx = std::llround(Lx / h);
        const long long Ny = std::llround(Ly / h);
        for (int cx = 0; cx < 2; ++cx)
        {
            for (int cy = 0; cy < 2; ++cy)
            {
                const long long i1  = cx ? (Nx - 1) : 0;
                const long long j1  = cy ? (Ny - 1) : 0;
                if (dmr::on) // the composed side rules, see dmr_ghost_value
                {
                    for (long long a = 1; a <= RAD; ++a)
                    {
                        for (long long b = 1; b <= RAD; ++b)
                        {
                            const long long gi = cx ? (Nx - 1 + a) : (-a);
                            const long long gj = cy ? (Ny - 1 + b) : (-b);
                            double*         g  = cell_ptr(level, gi, gj);
                            double          v[NC];
                            if (g == nullptr || !dmr_ghost_value(cell_ptr, level, gi, gj, Nx, Ny, h, v))
                            {
                                continue;
                            }
                            for (std::size_t vv = 0; vv < NC; ++vv)
                            {
                                g[vv] = v[vv];
                            }
                            n_fixed++;
                        }
                    }
                    continue;
                }
                const double*   src = cell_ptr(level, i1, j1);
                if (src == nullptr)
                {
                    continue;
                }
                // Sign the diagonal ghost must carry, derived by composing the
                // two side reflections that meet at this corner.
                // no-slip x + no-slip y : u antisymmetric in x AND in y, so
                // u(-x,-y) = -u(x,-y) = +u(x,y) -> plain copy.
                // no-slip x + symmetry y (the two TOP corners, where the
                // mid-plane meets an end wall): u is antisymmetric in x
                // but symmetric in y, v is antisymmetric in both, so
                //       (rho u, rho v) -> (-rho u, +rho v).
                // Outflow runs never take either branch.
                double sgn_mx = 1.0, sgn_my = 1.0;
                if (wall && cy == 1)
                {
                    sgn_mx = -1.0;
                }
                for (long long a = 1; a <= RAD; ++a)
                {
                    for (long long b = 1; b <= RAD; ++b)
                    {
                        const long long gi = cx ? (Nx - 1 + a) : (-a);
                        const long long gj = cy ? (Ny - 1 + b) : (-b);
                        double*         g  = cell_ptr(level, gi, gj);
                        if (g == nullptr)
                        {
                            continue;
                        }
                        for (std::size_t v = 0; v < NC; ++v)
                        {
                            g[v] = src[v];
                        }
                        g[1] *= sgn_mx;
                        g[2] *= sgn_my;
                        n_fixed++;
                    }
                }
            }
        }
    }
}

// The whole outer boundary band -- every ghost layer of every level from 0
// to max_level -- written with the case's boundary conditions. The five-point
// Harten detail reaches two cells outside the domain on every side, and
// samurai writes a level's boundary ghosts only next to leaves of that level,
// so without this fill the detail near a non-periodic boundary would read
// stale values and keep a refined rim. The loop starts at level 0, not at
// min_level: the detail at min_level - 1 decides whether min_level cells stay.
// Rules: Outflow = first interior cell of the row / column; Wall = mirror,
// x = 0, x = Lx, y = 0 no-slip (both momenta negated), y = Ly symmetry (normal
// momentum negated); a ghost outside in both directions takes the composition.
// Only ghosts are written, never a leaf.
//
// Census of the run record (stage_mode 0), one count per band position and
// fill, whatever the number of ranks: `written` = positions written by at
// least one rank (a rank writes the band ghosts its reference mesh holds),
// `absent` = positions no rank holds, on the levels where some rank holds
// cells; the ring / level / side / corner splits are the same counts. The
// per-rank bit maps are OR-ed over the ranks once per fill, so these counts are
// identical on every rank. `src_absent` (a held ghost whose source cell is
// missing, per rank) must stay 0; dev_max is the largest deviation of the value
// found in a ghost from the prescribed one (maximum over the ranks).
struct BdryFillStats
{
    unsigned long long written = 0, absent = 0, src_absent = 0;
    unsigned long long written_side = 0, written_corner = 0;
    unsigned long long absent_side = 0, absent_corner = 0;
    std::array<unsigned long long, 8>  absent_ring{}, written_ring{};
    std::array<unsigned long long, 32> absent_lvl{}, written_lvl{};
    double             dev_max   = 0.0; // how far the value found there was from the prescribed one
    long long          dev_level = -1, dev_i = 0, dev_j = 0, dev_ring = 0;
    int                dev_corner = 0;
    // Per-stage refresh only (per rank, stderr summary):
    unsigned long long leaf_checked = 0, leaf_mismatch = 0;
};

// The band positions of one level in the order of the fill: rows -GW .. Ny+GW-1;
// a row inside the domain has its GW ghosts on each side, a row outside all
// Nx + 2 GW of them. fn(gi, gj, a, b): a, b = distance outside in x, y (0 inside).
template <class Fn>
inline void for_each_band_ghost(long long Nx, long long Ny, long long GW, Fn&& fn)
{
    auto one = [&](long long gi, long long gj)
    {
        const long long a = (gi < 0) ? -gi : ((gi >= Nx) ? (gi - (Nx - 1)) : 0);
        const long long b = (gj < 0) ? -gj : ((gj >= Ny) ? (gj - (Ny - 1)) : 0);
        fn(gi, gj, a, b);
    };
    for (long long gj = -GW; gj < Ny + GW; ++gj)
    {
        if (gj >= 0 && gj < Ny)
        {
            for (long long gi = -GW; gi < 0; ++gi)
            {
                one(gi, gj);
            }
            for (long long gi = Nx; gi < Nx + GW; ++gi)
            {
                one(gi, gj);
            }
        }
        else
        {
            for (long long gi = -GW; gi < Nx + GW; ++gi)
            {
                one(gi, gj);
            }
        }
    }
}

// stage_mode = 1 refreshes side ghosts before each flux evaluation. The library
// fills a side ghost only if its adjacent boundary cell is a leaf at that level.
// Ghosts beside projection cells therefore need explicit refresh, especially
// after load balancing. Corners are handled by fix_corner_ghosts. Where the
// library already wrote a value, only the agreement counter is updated.
// stage_mode = 0 is collective (the census reduction).
template <class Field>
void fill_bdry_ghosts_bc(Field& f, double Lx, double Ly, BcKind bc, BdryFillStats& st, int stage_mode = 0)
{
    using mesh_t     = typename Field::mesh_t;
    using mesh_id_t  = typename mesh_t::mesh_id_t;

    const auto& mesh = f.mesh();
    double*     fd   = f.data();

    auto cell_ptr = [&](std::size_t level, long long i, long long j) -> double*
    {
        const long long k = flat_index(mesh[mesh_id_t::reference][level], i, j);
        return (k < 0) ? nullptr : fd + static_cast<std::size_t>(k) * NC;
    };

    const long long   GW   = static_cast<long long>(mesh.ghost_width());
    const std::size_t lmax = mesh.max_level();
    const std::size_t l0   = stage_mode ? mesh.min_level() : 0;
    const bool        wall = (bc == BcKind::Wall);

    auto is_leaf = [&](std::size_t level, long long i, long long j) -> bool
    {
        return flat_index(mesh[mesh_id_t::cells][level], i, j) >= 0;
    };
    auto extent = [&](std::size_t level, long long& Nx, long long& Ny)
    {
        const double h = mesh.cell_length(level);
        Nx             = std::llround(Lx / h);
        Ny             = std::llround(Ly / h);
        return Nx >= 1 && Ny >= 1; // coarser than one cell across: no interior to read from
    };

    // census bit maps (stage_mode 0): word 0 = levels with cells on this rank,
    // then one bit per band position held, then one per position written
    std::vector<long long> base(lmax + 2, 0);
    for (std::size_t level = l0; level <= lmax; ++level)
    {
        long long Nx = 0, Ny = 0;
        base[level + 1] = base[level] + (extent(level, Nx, Ny) ? 2 * GW * (Nx + Ny + 2 * GW) : 0);
    }
    const std::size_t               nw = stage_mode ? 0 : static_cast<std::size_t>((base[lmax + 1] + 63) / 64);
    std::vector<unsigned long long> bits(stage_mode ? 0 : 1 + 2 * nw, 0ULL);
    auto set_bit = [&](std::size_t word0, long long k)
    {
        bits[word0 + static_cast<std::size_t>(k >> 6)] |= 1ULL << (k & 63);
    };
    auto get_bit = [&](std::size_t word0, long long k) -> bool
    {
        return (bits[word0 + static_cast<std::size_t>(k >> 6)] >> (k & 63)) & 1ULL;
    };

    for (std::size_t level = l0; level <= lmax; ++level)
    {
        long long Nx = 0, Ny = 0;
        if (!extent(level, Nx, Ny))
        {
            continue;
        }
        if (mesh[mesh_id_t::reference][level].nb_cells() == 0)
        {
            continue; // nothing at this level
        }
        if (!stage_mode)
        {
            bits[0] |= 1ULL << level;
        }
        const double h = mesh.cell_length(level);
        long long    k = base[level]; // census position of the next ghost

        auto one_ghost = [&](long long gi, long long gj, long long a, long long b)
        {
            const long long pos = k++;
            const bool      xlo = (gi < 0), ylo = (gj < 0), yhi = (gj >= Ny);
            const bool      is_corner  = (a > 0 && b > 0);
            const long long ring       = std::max(a, b);
            bool            check_only = false;
            if (stage_mode)
            {
                if (is_corner)
                {
                    return; // fix_corner_ghosts owns the diagonal blocks
                }
                // the boundary-adjacent cell of this ghost's row / column
                const long long bi = (a > 0) ? (xlo ? 0 : (Nx - 1)) : gi;
                const long long bj = (b > 0) ? (ylo ? 0 : (Ny - 1)) : gj;
                check_only         = is_leaf(level, bi, bj);
            }

            double* g = cell_ptr(level, gi, gj);
            if (g == nullptr)
            {
                return;
            }
            if (!stage_mode)
            {
                set_bit(1, pos);
            }

            std::array<double, NC> v{};
            if (bc == BcKind::Dmr) // the same rules as DmrBcImpl, corners composed
            {
                if (!dmr_ghost_value(cell_ptr, level, gi, gj, Nx, Ny, h, v.data()))
                {
                    st.src_absent++;
                    return;
                }
            }
            else
            {
                // the a-th / b-th cell inside (the mirror image), and the first one inside
                const long long ia = xlo ? (a - 1) : (Nx - a);
                const long long ib = ylo ? (b - 1) : (Ny - b);
                const long long i1 = xlo ? 0 : (Nx - 1);
                const long long j1 = ylo ? 0 : (Ny - 1);
                const long long si = (a > 0) ? (wall ? ia : i1) : gi;
                const long long sj = (b > 0) ? (wall ? ib : j1) : gj;

                // momentum signs: the composition of the side rules that apply here
                double sgn_mx = 1.0, sgn_my = 1.0;
                if (wall)
                {
                    if (a > 0)
                    {
                        sgn_mx = -sgn_mx; // no-slip end wall: both components flip
                        sgn_my = -sgn_my;
                    }
                    if (b > 0)
                    {
                        sgn_my = -sgn_my; // the normal (y) momentum always flips
                        if (!yhi)
                        {
                            sgn_mx = -sgn_mx; // y = 0 is no-slip; y = Ly is symmetry
                        }
                    }
                }

                const double* src = cell_ptr(level, si, sj);
                if (src == nullptr)
                {
                    st.src_absent++;
                    return;
                }
                for (std::size_t vv = 0; vv < NC; ++vv)
                {
                    v[vv] = src[vv];
                }
                v[1] *= sgn_mx;
                v[2] *= sgn_my;
            }

            if (stage_mode)
            {
                if (check_only)
                {
                    st.leaf_checked++;
                    if (std::memcmp(g, v.data(), NC * sizeof(double)) != 0)
                    {
                        st.leaf_mismatch++;
                    }
                    return;
                }
                for (std::size_t vv = 0; vv < NC; ++vv)
                {
                    g[vv] = v[vv];
                }
                st.written++;
                return;
            }
            // What was in that ghost BEFORE we wrote it. On a constant state
            // any correctly written ghost must equal the constant, so this
            // number IS the defect: a ghost that was never written reads 0 and
            // the deviation comes out O(1).
            for (std::size_t vv = 0; vv < NC; ++vv)
            {
                const double d = std::fabs(g[vv] - v[vv]) / (std::fabs(v[vv]) + 1.0);
                if (std::isfinite(d) && d > st.dev_max)
                {
                    st.dev_max    = d;
                    st.dev_level  = static_cast<long long>(level);
                    st.dev_i      = gi;
                    st.dev_j      = gj;
                    st.dev_ring   = ring;
                    st.dev_corner = is_corner ? 1 : 0;
                }
            }
            for (std::size_t vv = 0; vv < NC; ++vv)
            {
                g[vv] = v[vv];
            }
            set_bit(1 + nw, pos);
        };
        for_each_band_ghost(Nx, Ny, GW, one_ghost);
    }
    if (stage_mode)
    {
        return;
    }

    // ---- census: the bit maps of all ranks, each band position counted once
    par::bor(bits);
    for (std::size_t level = l0; level <= lmax; ++level)
    {
        long long Nx = 0, Ny = 0;
        if (!((bits[0] >> level) & 1ULL) || !extent(level, Nx, Ny))
        {
            continue;
        }
        long long k = base[level];
        for_each_band_ghost(Nx, Ny, GW,
                            [&](long long, long long, long long a, long long b)
                            {
                                const long long   pos       = k++;
                                const bool        is_corner = (a > 0 && b > 0);
                                const std::size_t ridx      = static_cast<std::size_t>(std::min(std::max(a, b), 7LL));
                                if (get_bit(1 + nw, pos))
                                {
                                    st.written++;
                                    st.written_ring[ridx]++;
                                    st.written_lvl[level & 31U]++;
                                    (is_corner ? st.written_corner : st.written_side)++;
                                }
                                else if (!get_bit(1, pos))
                                {
                                    st.absent++;
                                    st.absent_ring[ridx]++;
                                    st.absent_lvl[level & 31U]++;
                                    (is_corner ? st.absent_corner : st.absent_side)++;
                                }
                            });
    }
}

template <class Field>
void attach_boundary_conditions(Field& q, const Config& c)
{
    if (c.periodic)
    {
        return;
    }
    if (c.bc == BcKind::Wall)
    {
        samurai::make_bc<Wall<2 * RAD>>(q);
    }
    else if (c.bc == BcKind::Dmr)
    {
        samurai::make_bc<DmrBc<2 * RAD>>(q);
    }
    else
    {
        samurai::make_bc<Outflow<2 * RAD>>(q);
    }
}
} // namespace
