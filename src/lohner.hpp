// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Löhner indicator and adaptation (paper Sect. 2.7).
//
// Indicator: MPI-AMRVAC refine_criterion = 3 (src/amr/mod_errest.t:63-199,
// lohner_grid), ported line by line:
//   numerator   = sum_{d,d2} (T_d(c+e_d2) - T_d(c-e_d2))^2, T_d(p) = w(p+e_d) - w(p-e_d)
//                 (+-2 stencil and the cross derivatives, :107-128);
//   denominator = sum_{d,d2} (|w(c+2e_d)-w(c)| + |w(c)-w(c-2e_d)|
//                 + eps*(|w(c+e_d2+e_d)|+|w(c+e_d2-e_d)|+|w(c-e_d2+e_d)|+|w(c-e_d2-e_d)|))^2 (:129-174);
//   chi = sum_v weight_v * sqrt(num_v / max(den_v, 1e-6)) (:79, :175), or the
//   maximum over the variables (FLASH4.8 gr_markRefineDerefine.F90:472-488).
// Neighbour values are the solver's own same-level cells of the reference mesh
// after the ghost update (projection where finer, prediction where coarser, as
// AMRVAC getbc) and, outside a wall, the boundary-condition ghosts.
// Rules: refine chi > r (level < lmax); a family of four sibling leaves merges
// only if each of them and their parent (indicator on the parent's own level)
// have chi < r_c = r/4 (FLASH Grid.rst:833-842); band = buffer_cells cells of
// the feature leaf's level (AMReX TagBoxArray::buffer, Chombo grow), also
// around parents with chi > r. One pass per adaptation event; the initial grid
// is iterated to its fixed point (at most max_level - min_level passes). There
// is no hysteresis band on the buffer itself.

#pragma once

#include "boundary.hpp"
#include "transfer_guard.hpp"

namespace
{
// Counters of the Löhner adaptation. Per rank until reduced in output.hpp,
// except `calls`, which every rank counts identically (collective passes).
struct LoDiag
{
    unsigned long long calls = 0;          // passes: initial passes + adaptation events
    // tags before graduation, in leaves: refine (own chi > r or band), of them by
    // the band, coarsen (whole family and parent below r_c)
    unsigned long long refine_tagged = 0, buffer_tagged = 0, coarsen_tagged = 0;
    // actual change after graduation, each counted once over the ranks
    unsigned long long parents_refined = 0, families_merged = 0;
    unsigned long long band_leaves = 0;    // leaves kept from coarsening by the band
    unsigned long long lo_missing = 0, sib_absent = 0; // gates: must stay 0
    unsigned long long jump_blocked = 0, above_lmin = 0; // leaves above lmin; of them chi >= r_crs beside a coarser leaf
    double             chi_max = 0.0;      // of the last pass
    unsigned long long bdry_written = 0, bdry_src_absent = 0; // fill_bdry_ghosts_bc census
    // parent level, each parent counted once over the ranks: evaluated parents,
    // stencil cells absent (gate: 0), parents above r_refine; and leaves whose
    // family passed the leaf test but was kept because the parent is not below r_c
    unsigned long long par_eval = 0, par_missing = 0, par_feature = 0, par_blocked = 0;
};

// stencil of the indicator (AMRVAC criterion 3):
// 0 centre, 1 (-2,0), 2 (-1,0), 3 (+1,0), 4 (+2,0), 5 (0,-2), 6 (0,-1), 7 (0,+1), 8 (0,+2),
// 9 (-1,-1), 10 (+1,-1), 11 (-1,+1), 12 (+1,+1)
constexpr int MM_DI[13] = {0, -2, -1, 1, 2, 0, 0, 0, 0, -1, 1, -1, 1};
constexpr int MM_DJ[13] = {0, 0, 0, 0, 0, -2, -1, 1, 2, -1, -1, 1, 1};

// mod_errest.t:63-199 for one variable on one cell, w[k] = value at offset k of MM_DI/MM_DJ.
// The operation order is the Fortran one (idims outer, idims2 inner, += in that order).
inline double amrvac_lohner_one(const double (&w)[13], double eps)
{
    // numerator (:107-128): tmp = w(jx) - w(hx) along idims (:114/:120), then (tmp(j2x) - tmp(h2x))**2 along idims2 (:126)
    const double txp = w[4] - w[0], txm = w[0] - w[1];      // T_x(+e_x), T_x(-e_x)
    const double txu = w[12] - w[11], txd = w[10] - w[9];   // T_x(+e_y), T_x(-e_y)
    const double tyr = w[12] - w[10], tyl = w[11] - w[9];   // T_y(+e_x), T_y(-e_x)
    const double tyu = w[8] - w[0], tyd = w[0] - w[5];      // T_y(+e_y), T_y(-e_y)
    double       num = 0.0;
    num              = num + (txp - txm) * (txp - txm);
    num              = num + (txu - txd) * (txu - txd);
    num              = num + (tyr - tyl) * (tyr - tyl);
    num              = num + (tyu - tyd) * (tyu - tyd);
    // denominator (:129-174): tmp2 = |w(ix+e_d)| + |w(ix-e_d)| (:146); tmp(ixM) = |w(+2e_d)-w| + |w-w(-2e_d)| (:156-157); (.. + eps*(..))**2 (:171-172)
    const double ax  = std::fabs(w[4] - w[0]) + std::fabs(w[0] - w[1]);
    const double ay  = std::fabs(w[8] - w[0]) + std::fabs(w[0] - w[5]);
    const double xxp = std::fabs(w[4]) + std::fabs(w[0]), xxm = std::fabs(w[0]) + std::fabs(w[1]);    // d=x, d2=x
    const double xyp = std::fabs(w[12]) + std::fabs(w[11]), xym = std::fabs(w[10]) + std::fabs(w[9]); // d=x, d2=y
    const double yxp = std::fabs(w[12]) + std::fabs(w[10]), yxm = std::fabs(w[11]) + std::fabs(w[9]); // d=y, d2=x
    const double yyp = std::fabs(w[8]) + std::fabs(w[0]), yym = std::fabs(w[0]) + std::fabs(w[5]);    // d=y, d2=y
    double       den = 0.0;
    den              = den + (ax + eps * (xxp + xxm)) * (ax + eps * (xxp + xxm));
    den              = den + (ax + eps * (xyp + xym)) * (ax + eps * (xyp + xym));
    den              = den + (ay + eps * (yxp + yxm)) * (ay + eps * (yxp + yxm));
    den              = den + (ay + eps * (yyp + yym)) * (ay + eps * (yyp + yym));
    return std::sqrt(num / std::max(den, 1.0e-6)); // epsilon = 1.0d-6 (:79), max(denominator, epsilon) (:175)
}

// One Löhner pass: indicator on every leaf and on the parent of every leaf,
// refine / coarsen tags, band, graduation, new mesh. Returns true when the mesh
// did not change.
template <class Field>
bool lohner_adapt(Field& q, const LoOpts& L, int buffer, const Config& c, LoDiag& LD, BdryFillStats& fill)
{
    using mesh_t     = typename Field::mesh_t;
    using mesh_id_t  = typename mesh_t::mesh_id_t;
    using interval_t = typename mesh_t::interval_t;
    using coord_t    = typename interval_t::value_t;

    auto& mesh = q.mesh();
    if (mesh.min_level() == mesh.max_level())
    {
        return true;
    }
    ++LD.calls;

    const double gam = c.gas.gamma;
    ghost_update(q);
    if (!c.periodic)
    {
        fill_bdry_ghosts_bc(q, c.Lx, c.Ly, c.bc, fill); // the boundary band, as for the Harten detail
    }

    const double*     qd   = q.data();
    const std::size_t ntot = mesh.nb_cells();
    const std::size_t lmin = mesh.min_level();
    const std::size_t lmax = mesh.max_level();
    const auto        per  = mesh.periodicity();
    // finest-level index box of the leaves (global) -> the domain at every level
    double bxl = 1e300, bxh = -1e300, byl = 1e300, byh = -1e300;
    samurai::for_each_interval(mesh[mesh_id_t::cells],
                               [&](std::size_t level, const auto& i, const auto& index)
                               {
                                   const long long sc = 1LL << (lmax - level);
                                   const long long j  = static_cast<long long>(index[0]);
                                   bxl                = std::min(bxl, static_cast<double>(static_cast<long long>(i.start) * sc));
                                   bxh                = std::max(bxh, static_cast<double>(static_cast<long long>(i.end) * sc));
                                   byl                = std::min(byl, static_cast<double>(j * sc));
                                   byh                = std::max(byh, static_cast<double>((j + 1) * sc));
                               });
    const long long ilo = static_cast<long long>(par::min(bxl));
    const long long ihi = static_cast<long long>(par::max(bxh));
    const long long jlo = static_cast<long long>(par::min(byl));
    const long long jhi = static_cast<long long>(par::max(byh));

    auto flat_of = [&](std::size_t lev, long long i, long long j) -> long long
    {
        return flat_index(mesh[mesh_id_t::reference][lev], i, j);
    };
    auto is_leaf_g = [&](std::size_t lev, long long i, long long j) -> bool
    {
        xt::xtensor_fixed<coord_t, xt::xshape<DIM>> cc;
        cc[0] = static_cast<coord_t>(i);
        cc[1] = static_cast<coord_t>(j);
        if (samurai::find(mesh[mesh_id_t::cells][lev], cc) >= 0)
        {
            return true;
        }
#ifdef SAMURAI_WITH_MPI
        for (const auto& nb : mesh.mpi_neighbourhood())
        {
            if (nb.mesh[mesh_id_t::cells][lev].nb_cells() != 0 && samurai::find(nb.mesh[mesh_id_t::cells][lev], cc) >= 0)
            {
                return true;
            }
        }
#endif
        return false;
    };
    auto var_of = [&](long long fl, char v) -> double
    {
        const double* d = qd + static_cast<std::size_t>(fl) * NC;
        switch (v)
        {
            case 'u': return d[1] / d[0];
            case 'v': return d[2] / d[0];
            case 'p': return (gam - 1.0) * (d[3] - 0.5 * (d[1] * d[1] + d[2] * d[2]) / d[0]);
            default: return d[0];
        }
    };
    std::vector<double> chi(ntot, 0.0);
    double              cmax = 0.0;
    // indicator of every parent of a leaf, on the parent's level (key = level, i, j of the parent)
    auto par_key = [](std::size_t l, long long i, long long j) -> unsigned long long
    {
        return (static_cast<unsigned long long>(l) << 56) ^ (static_cast<unsigned long long>(i & 0xFFFFFFFLL) << 28)
             ^ static_cast<unsigned long long>(j & 0xFFFFFFFLL);
    };
    struct ParChi
    {
        std::size_t lev;
        long long   i, j;
        double      chi;
    };
    std::vector<ParChi>                           par_list;
    std::unordered_map<unsigned long long, std::size_t> par_at;
    {
        // ---- MPI-AMRVAC refine_criterion 3 on every leaf ----
        const std::size_t nv   = L.vars.size();
        auto wrap_idx = [&](std::size_t lev, long long& wi, long long& wj, bool& outside_wall) -> bool
        {
            // wraps (wi, wj) into the domain along periodic directions; returns true if it wrapped
            const int       s  = static_cast<int>(lmax - lev);
            const long long x0 = ilo >> s, x1 = ihi >> s, y0 = jlo >> s, y1 = jhi >> s;
            bool            w  = false;
            outside_wall       = false;
            if (wi < x0 || wi >= x1)
            {
                if (per[0])
                {
                    wi = (wi < x0) ? wi + (x1 - x0) : wi - (x1 - x0);
                    w  = true;
                }
                else
                {
                    outside_wall = true;
                }
            }
            if (wj < y0 || wj >= y1)
            {
                if (per[1])
                {
                    wj = (wj < y0) ? wj + (y1 - y0) : wj - (y1 - y0);
                    w  = true;
                }
                else
                {
                    outside_wall = true;
                }
            }
            return w;
        };
        // the solver's own cell at (lev, i+di, j+dj): leaf, projection (finer), prediction (coarser; the
        // ghost_update value, positivity-limited), BC ghost (outside a wall) or the
        // periodic ghost / its periodic image; -1 = absent (counted, gate: must stay 0)
        auto mm_flat = [&](std::size_t lev, long long i, long long j, int di, int dj) -> long long
        {
            const long long ui = i + di, uj = j + dj;
            long long       f  = flat_of(lev, ui, uj);
            if (f >= 0)
            {
                return f;
            }
            long long wi = ui, wj = uj;
            bool      ow = false;
            if (wrap_idx(lev, wi, wj, ow))
            {
                f = flat_of(lev, wi, wj);
            }
            if (f < 0)
            {
                ++LD.lo_missing;
            }
            return f;
        };
        // is the face neighbour (i+di, j+dj) of a leaf at `lev` a coarser leaf, i.e. is its stencil value a
        // prediction (counter jump_blocked only)?
        auto beside_coarser = [&](std::size_t lev, long long i, long long j, int di, int dj) -> bool
        {
            long long wi = i + di, wj = j + dj;
            bool      ow = false;
            wrap_idx(lev, wi, wj, ow);
            if (ow || is_leaf_g(lev, wi, wj))
            {
                return false;
            }
            return lev > lmin && is_leaf_g(lev - 1, wi >> 1, wj >> 1);
        };
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& cl)
                               {
                                   const std::size_t fl  = static_cast<std::size_t>(cl.index);
                                   const std::size_t lev = cl.level;
                                   const long long   i   = static_cast<long long>(cl.indices[0]);
                                   const long long   j   = static_cast<long long>(cl.indices[1]);
                                   long long         fs[13];
                                   fs[0] = static_cast<long long>(fl);
                                   for (int k = 1; k < 13; ++k)
                                   {
                                       const long long f = mm_flat(lev, i, j, MM_DI[k], MM_DJ[k]);
                                       fs[k]             = (f < 0) ? static_cast<long long>(fl) : f;
                                   }
                                   double err = 0.0;
                                   double wv[13];
                                   for (std::size_t iv = 0; iv < nv; ++iv)
                                   {
                                       for (int k = 0; k < 13; ++k)
                                       {
                                           wv[k] = var_of(fs[k], L.vars[iv]);
                                       }
                                       if (L.combine == 1)
                                       {
                                           err = std::max(err, amrvac_lohner_one(wv, L.eps)); // FLASH: any variable
                                       }
                                       else
                                       {
                                           err = err + L.wts[iv] * amrvac_lohner_one(wv, L.eps); // mod_errest.t:175
                                       }
                                   }
                                   chi[fl] = err;
                                   cmax    = std::max(cmax, err);
                                   if (lev > lmin)
                                   {
                                       // leaves above lmin; of them, those with chi >= r_c beside a coarser leaf
                                       ++LD.above_lmin;
                                       const bool hc = beside_coarser(lev, i, j, -1, 0) || beside_coarser(lev, i, j, 1, 0)
                                                    || beside_coarser(lev, i, j, 0, -1) || beside_coarser(lev, i, j, 0, 1);
                                       if (hc && !(err < L.rcrs))
                                       {
                                           ++LD.jump_blocked;
                                       }
                                   }
                               });
        // ---- parent level: the same indicator on the parent of every leaf, with the parent's own stencil
        // (leaf, projection of finer leaves or prediction from coarser ones, as for the leaves above). A parent
        // refined because its indicator exceeded r_refine keeps that value here, so the family it created is
        // not coarsened in the next pass (ECOGEN Cell::chooseUnrefine; AMReX tags the coarse level).
        // Every rank owning a leaf child evaluates the parent; the counters take it once, on the rank that
        // owns its first leaf child in the order (0,0), (1,0), (0,1), (1,1).
        auto counts_parent = [&](std::size_t lev, long long pi, long long pj) -> bool
        {
            for (int bb = 0; bb < 2; ++bb)
            {
                for (int aa = 0; aa < 2; ++aa)
                {
                    const long long ci = 2 * pi + aa, cj = 2 * pj + bb;
                    if (flat_index(mesh[mesh_id_t::cells][lev], ci, cj) >= 0)
                    {
                        return true;
                    }
                    if (is_leaf_g(lev, ci, cj))
                    {
                        return false;
                    }
                }
            }
            return true;
        };
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& cl)
                               {
                                   const std::size_t lev = cl.level;
                                   if (lev <= lmin)
                                   {
                                       return;
                                   }
                                   const long long pi  = static_cast<long long>(cl.indices[0]) >> 1;
                                   const long long pj  = static_cast<long long>(cl.indices[1]) >> 1;
                                   const auto      key = par_key(lev - 1, pi, pj);
                                   if (par_at.count(key) != 0)
                                   {
                                       return;
                                   }
                                   const bool      mine = counts_parent(lev, pi, pj);
                                   const long long pc   = flat_of(lev - 1, pi, pj);
                                   if (pc < 0)
                                   {
                                       LD.par_missing += mine ? 1 : 0;
                                       par_at[key] = par_list.size();
                                       par_list.push_back(ParChi{lev - 1, pi, pj, 1e300}); // absent: never coarsened
                                       return;
                                   }
                                   long long fs[13];
                                   fs[0]                         = pc;
                                   const unsigned long long miss0 = LD.lo_missing;
                                   for (int k = 1; k < 13; ++k)
                                   {
                                       const long long f = mm_flat(lev - 1, pi, pj, MM_DI[k], MM_DJ[k]);
                                       fs[k]             = (f < 0) ? pc : f;
                                   }
                                   LD.par_missing += mine ? LD.lo_missing - miss0 : 0; // kept apart from the leaf gate
                                   LD.lo_missing = miss0;
                                   double err    = 0.0;
                                   double wv[13];
                                   for (std::size_t iv = 0; iv < nv; ++iv)
                                   {
                                       for (int k = 0; k < 13; ++k)
                                       {
                                           wv[k] = var_of(fs[k], L.vars[iv]);
                                       }
                                       if (L.combine == 1)
                                       {
                                           err = std::max(err, amrvac_lohner_one(wv, L.eps));
                                       }
                                       else
                                       {
                                           err = err + L.wts[iv] * amrvac_lohner_one(wv, L.eps);
                                       }
                                   }
                                   if (mine)
                                   {
                                       ++LD.par_eval;
                                       if (err > L.rref)
                                       {
                                           ++LD.par_feature;
                                       }
                                   }
                                   par_at[key] = par_list.size();
                                   par_list.push_back(ParChi{lev - 1, pi, pj, err});
                               });

    }
    LD.chi_max = par::max(cmax);

    // ---- flags ---------------------------------------------------------------
    std::vector<std::uint8_t> want_refine(ntot, 0), cflag(ntot, 0);
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cl)
                           {
                               const std::size_t fl = static_cast<std::size_t>(cl.index);
                               if (cl.level < lmax && chi[fl] > L.rref)
                               {
                                   want_refine[fl] = 1;
                               }
                               else if (cl.level > lmin && chi[fl] < L.rcrs)
                               {
                                   cflag[fl] = 1;
                               }
                           });

    // ---- band: tags grown by N cells of the tagged leaf's own level ----
    // AMReX AmrMesh::MakeNewGrids tags.buffer(n_error_buf[levc]) (AMReX_AmrMeshGridding.cpp:409), Chombo
    // AMRLevelPluto::tagCells localTags.grow(m_tagBufferSize) (AMRLevelPluto.cpp:442), SAMRAI tag_buffer: a
    // Chebyshev box of N cells of the tagging level around every tagged cell. In the cell tree the tag is set
    // on the leaf itself, so a feature leaf (chi > r_refine) at level l grows by N * 2^(lmax-l) finest cells.
    // A buffered cell is covered by level l+1 after the regrid: a band leaf at level <= l (< lmax) is refined,
    // a band leaf at level <= l+1 is not coarsened. fm = 1 + highest feature level whose box covers the cell.
    if (buffer > 0)
    {
        const long long           nx = ihi - ilo, ny = jhi - jlo;
        std::vector<std::uint8_t> fm(static_cast<std::size_t>(nx * ny), 0);
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& cl)
                               {
                                   const std::size_t fl = static_cast<std::size_t>(cl.index);
                                   if (!(chi[fl] > L.rref))
                                   {
                                       return;
                                   }
                                   const long long    sc  = 1LL << (lmax - cl.level);
                                   const long long    g   = static_cast<long long>(buffer) * sc;
                                   const std::uint8_t val = static_cast<std::uint8_t>(cl.level + 1);
                                   const long long    i0  = static_cast<long long>(cl.indices[0]) * sc - ilo - g;
                                   const long long    j0  = static_cast<long long>(cl.indices[1]) * sc - jlo - g;
                                   for (long long jj = j0; jj < j0 + sc + 2 * g; ++jj)
                                   {
                                       long long wj = jj;
                                       if (wj < 0 || wj >= ny)
                                       {
                                           if (!per[1])
                                           {
                                               continue;
                                           }
                                           wj = ((wj % ny) + ny) % ny;
                                       }
                                       for (long long ii = i0; ii < i0 + sc + 2 * g; ++ii)
                                       {
                                           long long wi = ii;
                                           if (wi < 0 || wi >= nx)
                                           {
                                               if (!per[0])
                                               {
                                                   continue;
                                               }
                                               wi = ((wi % nx) + nx) % nx;
                                           }
                                           std::uint8_t& m = fm[static_cast<std::size_t>(wj * nx + wi)];
                                           m               = std::max(m, val);
                                       }
                                   }
                               });
        // parents above r_refine mark the band of their level as well
        for (const ParChi& pr : par_list)
        {
            if (!(pr.chi > L.rref) || pr.chi > 1e299)
            {
                continue;
            }
            const long long    sc  = 1LL << (lmax - pr.lev);
            const long long    g   = static_cast<long long>(buffer) * sc;
            const std::uint8_t val = static_cast<std::uint8_t>(pr.lev + 1);
            const long long    i0  = pr.i * sc - ilo - g;
            const long long    j0  = pr.j * sc - jlo - g;
            for (long long jj = j0; jj < j0 + sc + 2 * g; ++jj)
            {
                long long wj = jj;
                if (wj < 0 || wj >= ny)
                {
                    if (!per[1])
                    {
                        continue;
                    }
                    wj = ((wj % ny) + ny) % ny;
                }
                for (long long ii = i0; ii < i0 + sc + 2 * g; ++ii)
                {
                    long long wi = ii;
                    if (wi < 0 || wi >= nx)
                    {
                        if (!per[0])
                        {
                            continue;
                        }
                        wi = ((wi % nx) + nx) % nx;
                    }
                    std::uint8_t& m = fm[static_cast<std::size_t>(wj * nx + wi)];
                    m               = std::max(m, val);
                }
            }
        }
#ifdef SAMURAI_WITH_MPI
        MPI_Allreduce(MPI_IN_PLACE, fm.data(), static_cast<int>(fm.size()), MPI_UNSIGNED_CHAR, MPI_MAX, static_cast<MPI_Comm>(par::world()));
#endif
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& cl)
                               {
                                   const std::size_t fl = static_cast<std::size_t>(cl.index);
                                   const long long   sc = 1LL << (lmax - cl.level);
                                   const long long   i0 = static_cast<long long>(cl.indices[0]) * sc - ilo;
                                   const long long   j0 = static_cast<long long>(cl.indices[1]) * sc - jlo;
                                   int               m  = 0;
                                   for (long long jj = j0; jj < j0 + sc; ++jj)
                                   {
                                       for (long long ii = i0; ii < i0 + sc; ++ii)
                                       {
                                           m = std::max(m, static_cast<int>(fm[static_cast<std::size_t>(jj * nx + ii)]));
                                       }
                                   }
                                   if (m == 0)
                                   {
                                       return;
                                   }
                                   const long long flev = m - 1;
                                   const long long lev  = static_cast<long long>(cl.level);
                                   if (flev >= lev - 1)
                                   {
                                       ++LD.band_leaves;
                                       cflag[fl] = 0; // covered by level flev+1 >= lev: never coarsened
                                   }
                                   if (cl.level < lmax && flev >= lev && !want_refine[fl])
                                   {
                                       want_refine[fl] = 1;
                                       ++LD.buffer_tagged;
                                   }
                               });
    }

    // ---- family test: all 2^d siblings are leaves flagged COARSEN ------------
    const double* cind = nullptr; // MPI: cflag incl. subdomain ghosts
#ifdef SAMURAI_WITH_MPI
    auto lo_ind = samurai::make_scalar_field<double>("lo_ind", mesh);
    lo_ind.resize();
    lo_ind.fill(0.0);
    {
        double* wi = lo_ind.data();
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& cl)
                               {
                                   const std::size_t fl = static_cast<std::size_t>(cl.index);
                                   wi[fl]               = cflag[fl] ? 1.0 : 0.0;
                               });
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            samurai::detail::exchange_subdomains_merged(level, lo_ind);
        }
        cind = lo_ind.data();
    }
#endif
    const std::uint8_t F_KEEP = static_cast<std::uint8_t>(samurai::CellFlag::keep);
    const std::uint8_t F_REF  = static_cast<std::uint8_t>(samurai::CellFlag::refine);
    const std::uint8_t F_CRS  = static_cast<std::uint8_t>(samurai::CellFlag::coarsen);

    auto               tag    = samurai::make_scalar_field<std::uint8_t>("lo_tag", mesh);
    tag.resize();
    tag.fill(0);
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cl)
                           {
                               const std::size_t fl = static_cast<std::size_t>(cl.index);
                               std::uint8_t      f  = F_KEEP;
                               if (want_refine[fl])
                               {
                                   f = F_REF;
                                   ++LD.refine_tagged;
                               }
                               else if (cflag[fl])
                               {
                                   const long long pi   = static_cast<long long>(cl.indices[0]) >> 1;
                                   const long long pj   = static_cast<long long>(cl.indices[1]) >> 1;
                                   bool            all  = true;
                                   for (int b = 0; b < 2 && all; ++b)
                                   {
                                       for (int a = 0; a < 2 && all; ++a)
                                       {
                                           const long long si = 2 * pi + a, sj = 2 * pj + b;
                                           if (!is_leaf_g(cl.level, si, sj))
                                           {
                                               all = false;
                                               break;
                                           }
                                           const long long f2 = flat_of(cl.level, si, sj);
                                           if (f2 < 0)
                                           {
                                               ++LD.sib_absent;
                                               all = false;
                                               break;
                                           }
                                           const std::size_t u = static_cast<std::size_t>(f2);
                                           all = (cind != nullptr) ? (cind[u] != 0.0) : (cflag[u] != 0);
                                       }
                                   }
                                   if (all)
                                   {
                                       const auto it = par_at.find(par_key(cl.level - 1, pi, pj));
                                       if (it != par_at.end() && par_list[it->second].chi < L.rcrs)
                                       {
                                           f = F_CRS;
                                           ++LD.coarsen_tagged;
                                       }
                                       else
                                       {
                                           ++LD.par_blocked;
                                       }
                                   }
                               }
                               tag[cl] = f;
                           });

    auto new_ca = samurai::update_cell_array_from_tag(mesh[mesh_id_t::cells], tag);
    const auto tg_pre = new_ca; // pre-graduation cells (transfer-guard records)
    samurai::make_graduation(new_ca,
                             mesh.domain_pyramid(),
                             mesh.mpi_neighbourhood(),
                             mesh.periodicity(),
                             mesh.graduation_width(),
                             mesh.max_stencil_radius());
    if (par::all(mesh[mesh_id_t::cells] == new_ca))
    {
        return true;
    }
    mesh_t new_mesh{new_ca, mesh};
    // actual change of this pass (after graduation), counted on the rank owning
    // the merged parent leaf / the new child (0,0) of a refined parent
    for (std::size_t lev = lmin; lev <= lmax; ++lev)
    {
        samurai::difference(new_mesh[mesh_id_t::cells][lev], mesh[mesh_id_t::cells][lev])(
            [&](const auto& xi, const auto& yz)
            {
                const long long j = static_cast<long long>(yz[0]);
                for (long long x = static_cast<long long>(xi.start); x < static_cast<long long>(xi.end); ++x)
                {
                    if (lev < lmax && is_leaf_g(lev + 1, 2 * x, 2 * j))
                    {
                        ++LD.families_merged;
                    }
                    else if (lev > lmin && (x & 1) == 0 && (j & 1) == 0 && is_leaf_g(lev - 1, x >> 1, j >> 1))
                    {
                        ++LD.parents_refined;
                    }
                }
            });
    }
    fields_update(new_mesh, q, &tg_pre); // through the transfer guard
    q.mesh().swap(new_mesh);
    return false;
}

// The Löhner adaptation of one run: the passes, the load-balancing cadence and
// the counters.
template <class Field>
class LohnerAdaptation
{
  public:

    LohnerAdaptation(Field& q, const RunOpts& O, const Config& c)
        : m_q(q)
        , m_O(O)
        , m_c(c)
    {
    }

    // initial mesh: passes until the mesh no longer changes (at most
    // max_level - min_level), the initial data set again after every pass
    template <class SetIC>
    void initial(SetIC&& set_ic)
    {
        const std::size_t npass = m_q.mesh().max_level() - m_q.mesh().min_level();
        for (std::size_t s = 0; s < npass; ++s)
        {
            const bool fixed = lohner_adapt(m_q, m_O.lo, m_O.amr_buffer, m_c, diag, fill);
            m_q.resize();
            set_ic();
            if (fixed)
            {
                break;
            }
        }
        m_balance.after_adaptation(m_q);
    }

    // one adaptation event of the time loop: one pass
    void adapt()
    {
        lohner_adapt(m_q, m_O.lo, m_O.amr_buffer, m_c, diag, fill);
        m_balance.after_adaptation(m_q);
    }

    LoDiag        diag;
    BdryFillStats fill;

  private:

    Field&         m_q;
    const RunOpts& m_O;
    const Config&  m_c;
    Rebalancer     m_balance;
};
} // namespace
