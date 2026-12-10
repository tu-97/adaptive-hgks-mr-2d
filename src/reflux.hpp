// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Coarse/fine flux correction (Sect. 2.6).
//
// Each stage stores, per leaf and face slot, the Gauss-point fluxes f and their
// time derivatives f_t (FluxReg). At a coarse/fine face the coarse face's
// Gauss-weighted values are replaced by the mean of the two fine half faces
// (apply_reflux, pass B of one_stage), so the coarse and fine sides exchange
// exactly the same time-integrated flux and the scheme stays conservative.
// build_reflux_faces lists these faces after every mesh change; under MPI the
// fine fluxes of faces whose fine side lives on another rank are fetched with
// samurai's subdomain exchange (exchange_flux_ghosts).

#pragma once

#include "case_setup.hpp"

namespace
{
// Per-stage counters of one_stage and apply_reflux (summed over the run).
struct StageDiag
{
    unsigned long long foot_x_short   = 0; // a stencil row shorter than the face footprint (x faces)
    unsigned long long foot_y_short   = 0;
    unsigned long long foot_x_missing = 0; // a stencil row absent from the reference mesh
    unsigned long long foot_y_missing = 0;
    unsigned long long reflux_applied = 0;
    double             reflux_max_jump = 0.0; // largest |fine mean - coarse| of rho replaced
    // coarse_fine_correction = 4 only: faces whose stage-2 flux value F(W*) was
    // left uncorrected, and the largest |fine mean - coarse| (rho) left on them.
    unsigned long long reflux_fstar_skipped = 0;
    double             reflux_fstar_jump    = 0.0;
};

// per leaf cell: 4 slots * 2 stages * ng Gauss points * (f, f_t) * NC (S1O2 uses stage 0 only)
struct FluxReg
{
    std::vector<double> d;
    int                 ng     = 1;
    std::size_t         stride = 0;

    void alloc(std::size_t ncells, int ngauss)
    {
        ng     = ngauss;
        stride = 4u * 2u * static_cast<std::size_t>(ng) * 2u * NC;
        d.assign(ncells * stride, 0.0);
    }

    inline double* at(std::size_t cell, int slot, int stage, int g, int which)
    {
        const std::size_t off = ((((static_cast<std::size_t>(slot) * 2u + static_cast<std::size_t>(stage)) * static_cast<std::size_t>(ng)
                                   + static_cast<std::size_t>(g))
                                  * 2u
                                  + static_cast<std::size_t>(which))
                                 * NC);
        return &d[cell * stride + off];
    }
};

// One coarse/fine face: the coarse cell `ci` owns face `slot_c`, the two fine
// cells `f0`, `f1` own the matching face `slot_f` on the other side.
struct RefluxFace
{
    long long ci;
    long long f0;
    long long f1;
    int       slot_c;
    int       slot_f;
};

// MPI: a coarse/fine face that straddles a subdomain
// boundary. The coarse leaf is owned by this rank, the two fine leaves by a
// neighbour. Pass A never evaluates a cell this rank does not own, so without
// the exchange below the coarse copy of that face keeps its own value while the
// two fine cells keep theirs, the telescoping sum stops cancelling and the
// conservation residual leaves round-off. What is needed is ONE-WAY only: the
// reflux replaces the COARSE face by the average of the two fine ones and
// leaves the fine faces alone, so only the coarse holding rank needs data.
// * remote_cells: the flat indices (in THIS rank's reference mesh, where they
// exist as subdomain ghosts) of the fine leaves owned by a neighbour;
// * cross_faces : how many faces needed it on this rank (each face is listed by
// the rank of its coarse leaf only); zero on one rank;
// * missing : a fine leaf that is not even a ghost here. Must stay 0; a
// non-zero value means the ghost band is too narrow for the reflux and the
// conservation gate would fail silently otherwise.
struct RefluxMPI
{
    std::vector<std::size_t> remote_cells;
    long long                cross_faces = 0;
    long long                missing     = 0;
    // face audit: every face of every leaf must meet a leaf of the same, the
    // next finer or the next coarser level on some rank (unresolved must stay 0)
    long long                unresolved     = 0;
    long long                audit_faces    = 0;
    int                      first_bad_lvl  = -1;
    long long                first_bad_i    = 0, first_bad_j = 0;
};

template <class Mesh>
void build_reflux_faces(const Mesh& mesh, double Lx, double Ly, bool periodic, std::vector<RefluxFace>& out, RefluxMPI& rmpi)
{
    using mesh_id_t  = typename Mesh::mesh_id_t;
    using interval_t = typename Mesh::interval_t;
    using coord_t    = typename interval_t::value_t;

    out.clear();
    rmpi.remote_cells.clear();
    rmpi.cross_faces = 0;
    rmpi.missing     = 0;
    rmpi.unresolved  = 0;
    rmpi.audit_faces = 0;
    // The finest OCCUPIED level is a property of the field, not of the rank: a
    // rank whose subdomain lies in the coarse part would otherwise skip its
    // coarse leaves that face a refined region owned by another rank.
    const std::size_t lmax_local = mesh[mesh_id_t::cells].max_level();
    const std::size_t lmax_glob  = static_cast<std::size_t>(par::max(static_cast<double>(lmax_local)));
    const std::size_t lmax       = lmax_glob;

    auto flat = [&](std::size_t lev, coord_t i, coord_t j) -> long long
    {
        return flat_index(mesh[mesh_id_t::reference][lev], i, j);
    };
    auto is_leaf_local = [&](std::size_t lev, coord_t i, coord_t j) -> bool
    {
        const auto& lca = mesh[mesh_id_t::cells][lev];
        xt::xtensor_fixed<coord_t, xt::xshape<DIM>> c;
        c[0] = i;
        c[1] = j;
        return samurai::find(lca, c) >= 0;
    };
    // The GLOBAL leaf test. mesh[cells] holds this rank's leaves only; each
    // entry of mesh.mpi_neighbourhood carries a copy of a neighbour's mesh
    // (samurai mesh.hpp MPI_Subdomain), refreshed after every mesh change. In a
    // serial build this is the local test.
    auto is_leaf = [&](std::size_t lev, coord_t i, coord_t j) -> bool
    {
        if (is_leaf_local(lev, i, j))
        {
            return true;
        }
#ifdef SAMURAI_WITH_MPI
        xt::xtensor_fixed<coord_t, xt::xshape<DIM>> c;
        c[0] = i;
        c[1] = j;
        for (const auto& nb : mesh.mpi_neighbourhood())
        {
            if (nb.mesh[mesh_id_t::cells][lev].nb_cells() != 0 && samurai::find(nb.mesh[mesh_id_t::cells][lev], c) >= 0)
            {
                return true;
            }
        }
#endif
        return false;
    };

    samurai::for_each_interval(mesh[mesh_id_t::cells],
                               [&](std::size_t level, const auto& i, const auto& index)
                               {
                                   if (level >= lmax)
                                   {
                                       return;
                                   }
                                   const std::size_t lf  = level + 1;
                                   const coord_t     Nfx = static_cast<coord_t>(std::llround(Lx / mesh.cell_length(lf)));
                                   const coord_t     Nfy = static_cast<coord_t>(std::llround(Ly / mesh.cell_length(lf)));
                                   auto              wrap = [&](coord_t x, coord_t N) -> coord_t
                                   {
                                       if (!periodic)
                                       {
                                           return x;
                                       }
                                       coord_t r = x % N;
                                       return r < 0 ? static_cast<coord_t>(r + N) : r;
                                   };
                                   auto inside = [&](coord_t x, coord_t N) -> bool
                                   {
                                       return periodic || (x >= 0 && x < N);
                                   };
                                   const coord_t j = static_cast<coord_t>(index[0]);

                                   auto add = [&](coord_t ic, coord_t jc, coord_t a0, coord_t b0, coord_t a1, coord_t b1, int slot_c, int slot_f)
                                   {
                                       if (!inside(a0, Nfx) || !inside(b0, Nfy) || !inside(a1, Nfx) || !inside(b1, Nfy))
                                       {
                                           return;
                                       }
                                       const coord_t w0 = wrap(a0, Nfx), x0w = wrap(b0, Nfy);
                                       const coord_t w1 = wrap(a1, Nfx), x1w = wrap(b1, Nfy);
                                       if (!is_leaf(lf, w0, x0w) || !is_leaf(lf, w1, x1w))
                                       {
                                           return;
                                       }
                                       // Periodic cross-rank face: when the two fine leaves sit across
                                       // the periodic boundary on another rank, this rank holds them only
                                       // as periodic ghost images at the UNWRAPPED index (e.g. j = -1).
                                       // A local leaf keeps the wrapped index, otherwise the periodic
                                       // image is used (filled by exchange_flux_ghosts).
                                       auto flat_fine = [&](coord_t a, coord_t b, coord_t aw, coord_t bw) -> long long
                                       {
                                           if (periodic && (a != aw || b != bw) && !is_leaf_local(lf, aw, bw))
                                           {
                                               const long long img = flat(lf, a, b);
                                               if (img >= 0)
                                               {
                                                   return img;
                                               }
                                           }
                                           return flat(lf, aw, bw);
                                       };
                                       const long long ci = flat(level, ic, jc);
                                       const long long f0 = flat_fine(a0, b0, w0, x0w);
                                       const long long f1 = flat_fine(a1, b1, w1, x1w);
                                       if (ci < 0 || f0 < 0 || f1 < 0)
                                       {
                                           rmpi.missing++;
                                           return;
                                       }
                                       // owned by a neighbour? then its flux must be fetched
                                       const bool l0 = is_leaf_local(lf, w0, x0w);
                                       const bool l1 = is_leaf_local(lf, w1, x1w);
                                       if (!l0 || !l1)
                                       {
                                           rmpi.cross_faces++;
                                           if (!l0)
                                           {
                                               rmpi.remote_cells.push_back(static_cast<std::size_t>(f0));
                                           }
                                           if (!l1)
                                           {
                                               rmpi.remote_cells.push_back(static_cast<std::size_t>(f1));
                                           }
                                       }
                                       out.push_back({ci, f0, f1, slot_c, slot_f});
                                   };

                                   const coord_t is = static_cast<coord_t>(i.start);
                                   const coord_t ie = static_cast<coord_t>(i.end);
                                   // x faces: only the two end faces of an interval can meet a finer level
                                   add(is, j, 2 * is - 1, 2 * j, 2 * is - 1, 2 * j + 1, SLOT_XLO, SLOT_XHI);
                                   add(ie - 1, j, 2 * ie, 2 * j, 2 * ie, 2 * j + 1, SLOT_XHI, SLOT_XLO);
                                   // y faces: the row below / above may change level anywhere along the run
                                   for (coord_t x = is; x < ie; ++x)
                                   {
                                       add(x, j, 2 * x, 2 * j - 1, 2 * x + 1, 2 * j - 1, SLOT_YLO, SLOT_YHI);
                                       add(x, j, 2 * x, 2 * j + 2, 2 * x + 1, 2 * j + 2, SLOT_YHI, SLOT_YLO);
                                   }
                               });
    std::sort(rmpi.remote_cells.begin(), rmpi.remote_cells.end());
    rmpi.remote_cells.erase(std::unique(rmpi.remote_cells.begin(), rmpi.remote_cells.end()), rmpi.remote_cells.end());

    // ---- the audit (see RefluxMPI::unresolved) ------------------------------
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cell)
                           {
                               const std::size_t lev = cell.level;
                               const double      h   = mesh.cell_length(lev);
                               const coord_t     Nx  = static_cast<coord_t>(std::llround(Lx / h));
                               const coord_t     Ny  = static_cast<coord_t>(std::llround(Ly / h));
                               const coord_t     ci  = static_cast<coord_t>(cell.indices[0]);
                               const coord_t     cj  = static_cast<coord_t>(cell.indices[1]);
                               const coord_t     dx[4] = {-1, 1, 0, 0};
                               const coord_t     dy[4] = {0, 0, -1, 1};
                               for (int f = 0; f < 4; ++f)
                               {
                                   coord_t ni = ci + dx[f];
                                   coord_t nj = cj + dy[f];
                                   if (ni < 0 || ni >= Nx || nj < 0 || nj >= Ny)
                                   {
                                       if (!periodic)
                                       {
                                           continue; // physical boundary
                                       }
                                       ni = static_cast<coord_t>(((ni % Nx) + Nx) % Nx);
                                       nj = static_cast<coord_t>(((nj % Ny) + Ny) % Ny);
                                   }
                                   rmpi.audit_faces++;
                                   if (is_leaf(lev, ni, nj))
                                   {
                                       continue; // same level
                                   }
                                   bool ok = false;
                                   if (lev < lmax_glob)
                                   {
                                       for (int cy = 0; cy < 2 && !ok; ++cy)
                                       {
                                           for (int cx = 0; cx < 2 && !ok; ++cx)
                                           {
                                               ok = is_leaf(lev + 1, 2 * ni + cx, 2 * nj + cy);
                                           }
                                       }
                                   }
                                   if (!ok && lev > 0)
                                   {
                                       ok = is_leaf(lev - 1, ni >> 1, nj >> 1);
                                   }
                                   if (!ok)
                                   {
                                       if (rmpi.first_bad_lvl < 0)
                                       {
                                           rmpi.first_bad_lvl = static_cast<int>(lev);
                                           rmpi.first_bad_i   = static_cast<long long>(ci);
                                           rmpi.first_bad_j   = static_cast<long long>(cj);
                                       }
                                       rmpi.unresolved++;
                                   }
                               }
                           });
}

// Components of the face-flux exchange field: 4 face slots * NGAUSS_MAX Gauss
// points * 2 S2O4 moments (f, f_t) * NC. A run with fewer Gauss points fills the
// first ones of every slot. One stage at a time, which is all the reflux consumes.
constexpr std::size_t NFX = 4u * static_cast<std::size_t>(NGAUSS_MAX) * 2u * NC;

inline std::size_t fx_comp(int slot, int g, int which, std::size_t v)
{
    return static_cast<std::size_t>(((slot * NGAUSS_MAX + g) * 2 + which)) * NC + v;
}

#ifdef SAMURAI_WITH_MPI
// The pass A / pass B interface exchange across ranks. Every local leaf
// publishes the face fluxes it just computed for THIS stage into a samurai
// field; samurai's own subdomain exchange then copies them into the matching
// ghost cells of the neighbouring ranks (exactly the routine update_ghost_mr
// uses, so the interface sets and the pack order are the library's, not ours);
// the fine leaves that a neighbour owns are finally copied back into this
// rank's flux register, where apply_reflux finds them unchanged. The values
// are bit-for-bit the ones the holding rank used in its own update, so the coarse
// face becomes exactly the average of the two fine faces and the telescoping
// sum cancels to round-off across the rank boundary too.
template <class FxField, class Mesh>
void exchange_flux_ghosts(FluxReg& FR, FxField& fx, const Mesh& mesh, const std::vector<std::size_t>& remote, int stage, int ng)
{
    using mesh_id_t = typename Mesh::mesh_id_t;
    double* fd      = fx.data();

    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cell)
                           {
                               const std::size_t fl = static_cast<std::size_t>(cell.index);
                               double*           d  = fd + fl * NFX;
                               for (int slot = 0; slot < 4; ++slot)
                               {
                                   for (int g = 0; g < ng; ++g)
                                   {
                                       for (int which = 0; which < 2; ++which)
                                       {
                                           const double* srcp = FR.at(fl, slot, stage, g, which);
                                           for (std::size_t v = 0; v < NC; ++v)
                                           {
                                               d[fx_comp(slot, g, which, v)] = srcp[v];
                                           }
                                       }
                                   }
                               }
                           });

    for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
    {
        // the library's own subdomain exchange (namespace samurai::detail in
        // samurai 0.33.0), so the interface sets and the pack order are its own
        samurai::detail::exchange_subdomains_merged(level, fx);
        // periodic ghost images of a neighbour's leaves (see flat_fine in
        // build_reflux_faces); the same order update_ghost_mr uses, and a no-op
        // without communication on a non-periodic mesh
        samurai::update_ghost_periodic(level, fx);
    }

    for (const std::size_t fl : remote)
    {
        const double* d = fd + fl * NFX;
        for (int slot = 0; slot < 4; ++slot)
        {
            for (int g = 0; g < ng; ++g)
            {
                for (int which = 0; which < 2; ++which)
                {
                    double* dst = FR.at(fl, slot, stage, g, which);
                    for (std::size_t v = 0; v < NC; ++v)
                    {
                        dst[v] = d[fx_comp(slot, g, which, v)];
                    }
                }
            }
        }
    }
}
#endif

// Pass B. The coarse face of a coarse/fine pair is replaced by the length
// weighted average of the two fine faces: the coarse face is twice as long, so
// the weights are 1/2 and 1/2. The Gauss points of the coarse face and of the
// fine faces do not coincide, so the replacement is made on the Gauss-weighted
// face average (which is the quantity the update actually consumes: the Gauss
// weights sum to one exactly for 1, 2 and 3 points).  Both S2O4 moments f and f_t
// are replaced.
// Ablation modes (input key coarse_fine_correction, Config::reflux_mode):
// 0 = full correction (production); 1 = correct the flux f only, leave its time
// derivative f_t uncorrected; 2 = correct both moments in stage 1 only, none in
// stage 2; 3 = no coarse/fine correction at all; 4 = everything except the
// stage-2 flux value F(W*) (stage == 1, which == 0), whose final-update
// coefficient timecoefficient[1][1][0] is 0 (Sect. 2.6: the result equals
// mode 0 bit for bit; the jump left on F(W*) is recorded in reflux_fstar_jump).
void apply_reflux(const std::vector<RefluxFace>& RF, FluxReg& FR, int stage, const Config& c, StageDiag& D)
{
    const int ng   = c.gausspoint;
    const int mode = c.reflux_mode;
    if (mode == 3 || (mode == 2 && stage == 1))
    {
        return;
    }
    for (const auto& e : RF)
    {
        for (int which = 0; which < 2; ++which)
        {
            if (mode == 1 && which == 1)
            {
                continue;
            }
            double S0[NC] = {0.0, 0.0, 0.0, 0.0};
            double S1[NC] = {0.0, 0.0, 0.0, 0.0};
            double Sc[NC] = {0.0, 0.0, 0.0, 0.0};
            for (int g = 0; g < ng; ++g)
            {
                const double* a = FR.at(static_cast<std::size_t>(e.f0), e.slot_f, stage, g, which);
                const double* b = FR.at(static_cast<std::size_t>(e.f1), e.slot_f, stage, g, which);
                const double* o = FR.at(static_cast<std::size_t>(e.ci), e.slot_c, stage, g, which);
                for (std::size_t v = 0; v < NC; ++v)
                {
                    S0[v] += c.gauss_weight[g] * a[v];
                    S1[v] += c.gauss_weight[g] * b[v];
                    Sc[v] += c.gauss_weight[g] * o[v];
                }
            }
            double val[NC];
            for (std::size_t v = 0; v < NC; ++v)
            {
                val[v] = 0.5 * (S0[v] + S1[v]);
            }
            if (mode == 4 && stage == 1 && which == 0)
            {
                D.reflux_fstar_jump = std::max(D.reflux_fstar_jump, std::fabs(val[0] - Sc[0]));
                D.reflux_fstar_skipped++;
                continue;
            }
            if (which == 0)
            {
                D.reflux_max_jump = std::max(D.reflux_max_jump, std::fabs(val[0] - Sc[0]));
            }
            for (int g = 0; g < ng; ++g)
            {
                double* o = FR.at(static_cast<std::size_t>(e.ci), e.slot_c, stage, g, which);
                for (std::size_t v = 0; v < NC; ++v)
                {
                    o[v] = val[v];
                }
            }
        }
        D.reflux_applied++;
    }
}
} // namespace
