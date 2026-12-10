// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// The two positivity-preserving limiters.
//
// ppred: the limiter of the interlevel PREDICTION (always on). Pan, Hu & Adams
//   2018 (arXiv:1807.07053) Sec. 3.1, Prop. 1 / Eqs. (17)-(20) / Thm 2: the
//   high-order prediction U^ of the 2^d children of one parent U is shrunk
//   towards U by ONE factor theta shared by the siblings (theta = weight of the
//   high-order value), first for the density (Eqs. 17/18), then for the
//   pressure (Eqs. 20/19). Convex weights keep the children's mean equal to the
//   parent (conservative). Floors eps_rho = min(1e-13, rho0_min), eps_p =
//   min(1e-13, p0_min), the minima of the initial leaves. It acts on new
//   children (refinement, transfer guard) and on prediction ghosts
//   (prediction.hpp).
// ppflux: the positivity-preserving FLUX limiter (input key
//   positivity_flux_limiter), applied in pass C of one_stage.
// Counters are plain increments (serial loops); MPI sums at output.

#pragma once

#include "reflux.hpp"

namespace
{
namespace ppred
{
struct State
{
    double             eps_rho = 1e-13, eps_p = 1e-13;
    double             gamma   = 1.4;
    unsigned long long groups_refine  = 0; // parents examined at refinement
    unsigned long long calls_refine   = 0; // ... whose sibling group got theta < 1
    // prediction ghosts examined, summed over the ghost updates; a rank predicts
    // only the ghosts inside its own subdomain (pp_update_ghost_mr), so each
    // ghost is counted once whatever the number of ranks
    unsigned long long ghosts         = 0;
    unsigned long long calls_ghost    = 0; // ... whose sibling group got theta < 1
    unsigned long long rho_limited    = 0; // groups where the density step fired
    unsigned long long p_limited      = 0; // groups where the pressure step fired
    unsigned long long parent_bad     = 0; // parent itself below a floor: theta clamped to 0
    unsigned long long post_bad       = 0; // a child still rho<=0 or p<=0 after limiting (must be 0)
    unsigned long long replica_mismatch = 0; // our sibling recomputation != library ghost value (must be 0)
    double             theta_min = 1.0;
};
static State g;

inline double pressure(const double* W, double gam)
{
    return (gam - 1.0) * (W[3] - 0.5 * (W[1] * W[1] + W[2] * W[2]) / W[0]);
}

// One sibling group: C[k] (k < 4) the high-order children, P the parent.
// Returns true when a factor fired (C then holds the limited children).
inline bool limit_siblings(double C[4][NC], const double P[NC])
{
    const double er = g.eps_rho, ep = g.eps_p, gam = g.gamma;
    bool         fired = false;
    double       th_r  = 1.0, th_p = 1.0;
    // Eq. (17): "if rho(U^_k) < eps_rho for any sibling", theta_rho = min_k of
    // (rho(U) - eps)/(rho(U) - rho(U^_k)) over the siblings below the floor
    // (= the smallest child, the map is increasing in rho(U^_k) < rho(U)).
    double rmin = C[0][0];
    for (int k = 1; k < 4; ++k)
    {
        rmin = std::min(rmin, C[k][0]);
    }
    if (rmin < er)
    {
        th_r = (P[0] - er) / (P[0] - rmin);
        if (!(th_r > 0.0))
        {
            th_r = 0.0; // parent not admissible in density (or NaN): first-order prediction
            ++g.parent_bad;
        }
        if (th_r > 1.0)
        {
            th_r = 1.0;
        }
        for (int k = 0; k < 4; ++k) // Eq. (18), corrected reading: theta weights U^
        {
            for (std::size_t n = 0; n < NC; ++n)
            {
                C[k][n] = th_r * C[k][n] + (1.0 - th_r) * P[n];
            }
        }
        ++g.rho_limited;
        fired = true;
    }
    // Eq. (20) on the density-limited children U^* (deviation: the paper prints
    // the unlimited U^, whose rho may be <= 0 and p meaningless once Eq. (17)
    // fired; identical to the paper whenever the density step did not fire).
    double pmin = pressure(C[0], gam);
    for (int k = 1; k < 4; ++k)
    {
        pmin = std::min(pmin, pressure(C[k], gam));
    }
    if (pmin < ep)
    {
        const double pP = pressure(P, gam);
        th_p            = (pP - ep) / (pP - pmin);
        if (!(th_p > 0.0))
        {
            th_p = 0.0;
            ++g.parent_bad;
        }
        if (th_p > 1.0)
        {
            th_p = 1.0;
        }
        for (int k = 0; k < 4; ++k) // Eq. (19)
        {
            for (std::size_t n = 0; n < NC; ++n)
            {
                C[k][n] = th_p * C[k][n] + (1.0 - th_p) * P[n];
            }
        }
        ++g.p_limited;
        fired = true;
    }
    if (fired)
    {
        g.theta_min = std::min(g.theta_min, th_r * th_p);
        for (int k = 0; k < 4; ++k)
        {
            if (!(C[k][0] > 0.0 && pressure(C[k], gam) > 0.0))
            {
                ++g.post_bad;
            }
        }
    }
    return fired;
}
} // namespace ppred

// ----------------------------------------------------------------------------
// Positivity-preserving FLUX limiter (input key positivity_flux_limiter), Hu,
// Adams & Shu 2013 (JCP 242:169) Sec. 2.2 Eqs. (11)-(16), 2-D Eq. (28) with
// a_x = a_y = 1/2.
//
// Each S2O4 stage is ONE update from W^n, W^(s) = W^n + (1/h) sum of the net
// time-integrated face fluxes X^(s) (pass C of one_stage: the Gauss- and
// stage-weighted sum of f, f_t). X^(s) is blended with tau_s * F_LF(W^n)
// (tau_0 = dt/2, tau_1 = dt): density first, then pressure; theta per face =
// min over the two cells' half states U -/+ 4 X / h (Eq. 28, a = 1/2). At a
// coarse/fine face each fine half face is limited (fine AND coarse half state,
// the coarse cell's half state uses its own width) and the coarse face takes
// the mean of the two limited halves = the reflux rule, so the limited flux is
// single-valued and exactly conservative. Every quantity is computed from data
// both sides hold bit for bit (own FR copy, W^n incl. ghosts captured at stage
// 0, global wave speeds), so both sides get the same theta without
// communication. An untriggered face keeps its value.
// ----------------------------------------------------------------------------
namespace ppflux
{
enum Kind : unsigned char
{
    K_NONE    = 0, // unresolved (counted in `missing`, never limited)
    K_SAME    = 1, // same-level neighbour (local, remote or periodic image)
    K_BDRY    = 2, // physical boundary: the ghost side has no update, only this cell's half state counts
    K_COARSER = 3, // this cell is the FINE side, n0 = the coarse leaf
    K_FINER   = 4  // this cell is the COARSE side, n0/n1 = the two fine leaves, nslot = their slot
};
struct Slot
{
    unsigned char kind  = K_NONE;
    int           nslot = -1;
    long long     n0 = -1, n1 = -1;
};
struct State
{
    bool               on      = false;
    double             eps_rho = 1e-13, eps_p = 1e-13;
    double             gamma   = 1.4;
    double             alpha[2] = {0.0, 0.0}; // global max |u|+c, |v|+c of W^n
    unsigned long long faces      = 0; // face evaluations counted once (by the lower/left side)
    unsigned long long calls      = 0; // ... where theta < 1
    unsigned long long calls_rho  = 0; // ... where the density step fired
    unsigned long long calls_p    = 0; // ... where the pressure step fired
    unsigned long long lf_unsafe  = 0; // a half state of the LF flux itself below a floor: theta = 0 (CFL beyond Eq. 13)
    unsigned long long missing    = 0; // unresolved face topology (must be 0)
    unsigned long long cells_hit  = 0; // cell updates with at least one limited face
    double             theta_min  = 1.0;
};
static State g;

inline double press(const double* W, double gam)
{
    if (!(W[0] > 0.0))
    {
        return -1e300;
    }
    return (gam - 1.0) * (W[3] - 0.5 * (W[1] * W[1] + W[2] * W[2]) / W[0]);
}

// Euler flux along axis d (0 = x, 1 = y), global frame (rho, rho u, rho v, E)
inline void phys_flux(const double* W, int d, double gam, double F[NC])
{
    const double r = W[0], u = W[1] / r, v = W[2] / r, p = press(W, gam);
    const double un = (d == 0) ? u : v;
    F[0]            = W[d + 1];
    F[1]            = W[1] * un + ((d == 0) ? p : 0.0);
    F[2]            = W[2] * un + ((d == 1) ? p : 0.0);
    F[3]            = un * (W[3] + p);
}

// One face: X = net time-integrated flux along +axis d, A = the lower cell
// (width hA), B = the upper cell (width hB), act* = that side is a real cell.
// Returns true when a factor fired; Xo then holds F** of Eq. (16).
inline bool limit_face(const double X[NC], const double* UA, double hA, bool actA, const double* UB, double hB, bool actB, double tau,
                       int d, bool count, double Xo[NC])
{
    const double gam = g.gamma, er = g.eps_rho, ep = g.eps_p, al = g.alpha[d];
    double       FA[NC], FB[NC], XLF[NC];
    phys_flux(UA, d, gam, FA);
    phys_flux(UB, d, gam, FB);
    for (std::size_t v = 0; v < NC; ++v)
    {
        XLF[v] = tau * 0.5 * (FA[v] + FB[v] - al * (UB[v] - UA[v])); // Eq. (12) over tau
    }
    const double sA = -4.0 / hA, sB = 4.0 / hB; // half states U -/+ 2 lambda_x F, lambda_x = dt/(h a_x), a_x = 1/2
    if (count)
    {
        ++g.faces;
    }
    // ---- density (steps 1-4): linear in U, exact theta
    auto th_rho = [&](const double* U, double sg, const double* Xf) -> double
    {
        const double rH = U[0] + sg * Xf[0];
        if (!(rH < er))
        {
            return 1.0;
        }
        const double rL = U[0] + sg * XLF[0];
        if (!(rL >= er))
        {
            if (count)
            {
                ++g.lf_unsafe;
            }
            return 0.0;
        }
        return (er - rL) / (rH - rL); // (1-th) rho(U^LF) + th rho(U^+) = eps
    };
    double th_r = 1.0;
    if (actA)
    {
        th_r = std::min(th_r, th_rho(UA, sA, X));
    }
    if (actB)
    {
        th_r = std::min(th_r, th_rho(UB, sB, X));
    }
    th_r = std::max(0.0, std::min(1.0, th_r));
    double X1[NC];
    for (std::size_t v = 0; v < NC; ++v)
    {
        X1[v] = (th_r < 1.0) ? ((1.0 - th_r) * XLF[v] + th_r * X[v]) : X[v];
    }
    // ---- pressure (steps 1'-4') on the density-limited flux, linear interpolation (sufficient: p concave)
    auto th_prs = [&](const double* U, double sg) -> double
    {
        double H[NC], L[NC];
        for (std::size_t v = 0; v < NC; ++v)
        {
            H[v] = U[v] + sg * X1[v];
            L[v] = U[v] + sg * XLF[v];
        }
        const double pH = press(H, gam);
        if (!(pH < ep))
        {
            return 1.0;
        }
        const double pL = press(L, gam);
        if (!(pL >= ep))
        {
            if (count)
            {
                ++g.lf_unsafe;
            }
            return 0.0;
        }
        return (ep - pL) / (pH - pL);
    };
    double th_p = 1.0;
    if (actA)
    {
        th_p = std::min(th_p, th_prs(UA, sA));
    }
    if (actB)
    {
        th_p = std::min(th_p, th_prs(UB, sB));
    }
    th_p = std::max(0.0, std::min(1.0, th_p));
    if (!(th_r < 1.0) && !(th_p < 1.0))
    {
        return false;
    }
    for (std::size_t v = 0; v < NC; ++v)
    {
        Xo[v] = (th_p < 1.0) ? ((1.0 - th_p) * XLF[v] + th_p * X1[v]) : X1[v]; // Eq. (16)
    }
    if (count)
    {
        ++g.calls;
        if (th_r < 1.0)
        {
            ++g.calls_rho;
        }
        if (th_p < 1.0)
        {
            ++g.calls_p;
        }
        g.theta_min = std::min(g.theta_min, th_r * th_p);
    }
    return true;
}
} // namespace ppflux

// the flux-limiter context handed to one_stage (nullptr = limiter off)
struct PPFCtx
{
    const std::vector<ppflux::Slot>* topo = nullptr; // 4 per leaf, in for_each_cell(cells) order
    const std::vector<double>*       qn   = nullptr; // W^n on every cell incl. ghosts (stage-0 ghost update)
};

// The net time-integrated flux of one face slot of one cell for this stage, global frame, along +axis -- pass C's Xg arithmetic
// verbatim (stage sum, rotation), then summed over the Gauss points.
inline void ppf_net_face(FluxReg& FR, std::size_t fl, int slot, int stage, const Config& c, double X[NC])
{
    double nrm[2];
    nrm[0] = (slot < 2) ? 1.0 : 0.0;
    nrm[1] = (slot < 2) ? 0.0 : 1.0;
    for (std::size_t v = 0; v < NC; ++v)
    {
        X[v] = 0.0;
    }
    for (int g = 0; g < c.gausspoint; ++g)
    {
        double Xg[NC];
        for (std::size_t v = 0; v < NC; ++v)
        {
            double Flux = 0.0;
            for (int s = 0; s < stage + 1; ++s)
            {
                const double* pf  = FR.at(fl, slot, s, g, 0);
                const double* pft = FR.at(fl, slot, s, g, 1);
                Flux              = Flux + c.gauss_weight[g] * (c.timecoefficient[stage][s][0] * pf[v] + c.timecoefficient[stage][s][1] * pft[v]);
            }
            Xg[v] = Flux;
        }
        hgks2d::local_to_global_inplace(Xg, nrm);
        for (std::size_t v = 0; v < NC; ++v)
        {
            X[v] += Xg[v];
        }
    }
}

// Classify the four faces of every leaf, in
// for_each_cell(cells) order (the order pass C visits them). Same leaf test
// as build_reflux_faces (local + neighbour meshes); the coarse side's two fine
// leaves come from RF itself so that they are exactly the reflux pair.
template <class Mesh>
void ppf_build_topology(const Mesh& mesh, double Lx, double Ly, bool periodic, const std::vector<RefluxFace>& RF,
                        std::vector<ppflux::Slot>& topo, unsigned long long& missing)
{
    using mesh_id_t  = typename Mesh::mesh_id_t;
    using interval_t = typename Mesh::interval_t;
    using coord_t    = typename interval_t::value_t;
    auto flat = [&](std::size_t lev, coord_t i, coord_t j) -> long long
    {
        return flat_index(mesh[mesh_id_t::reference][lev], i, j);
    };
    auto is_leaf = [&](std::size_t lev, coord_t i, coord_t j) -> bool
    {
        xt::xtensor_fixed<coord_t, xt::xshape<DIM>> cc;
        cc[0] = i;
        cc[1] = j;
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
    std::unordered_map<long long, std::size_t> coarse_of;
    coarse_of.reserve(RF.size() * 2 + 1);
    for (std::size_t e = 0; e < RF.size(); ++e)
    {
        coarse_of[RF[e].ci * 4 + RF[e].slot_c] = e;
    }
    topo.clear();
    topo.reserve(mesh.nb_cells(mesh_id_t::cells) * 4);
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cell)
                           {
                               const std::size_t lev = cell.level;
                               const double      h   = mesh.cell_length(lev);
                               const coord_t     Nx  = static_cast<coord_t>(std::llround(Lx / h));
                               const coord_t     Ny  = static_cast<coord_t>(std::llround(Ly / h));
                               const coord_t     ci  = static_cast<coord_t>(cell.indices[0]);
                               const coord_t     cj  = static_cast<coord_t>(cell.indices[1]);
                               const long long   me  = static_cast<long long>(cell.index);
                               for (int slot = 0; slot < 4; ++slot)
                               {
                                   ppflux::Slot sl;
                                   const coord_t ni  = ci + ((slot == SLOT_XLO) ? -1 : (slot == SLOT_XHI) ? 1 : 0);
                                   const coord_t nj  = cj + ((slot == SLOT_YLO) ? -1 : (slot == SLOT_YHI) ? 1 : 0);
                                   const bool    out = (ni < 0 || ni >= Nx || nj < 0 || nj >= Ny);
                                   if (out && !periodic)
                                   {
                                       sl.kind = ppflux::K_BDRY;
                                       sl.n0   = flat(lev, ni, nj);
                                   }
                                   else
                                   {
                                       const coord_t niw = periodic ? static_cast<coord_t>(((ni % Nx) + Nx) % Nx) : ni;
                                       const coord_t njw = periodic ? static_cast<coord_t>(((nj % Ny) + Ny) % Ny) : nj;
                                       auto          fl2 = [&](std::size_t l, coord_t a, coord_t b, coord_t aw, coord_t bw) -> long long
                                       {
                                           const long long x = flat(l, a, b);
                                           return (x >= 0) ? x : flat(l, aw, bw);
                                       };
                                       if (is_leaf(lev, niw, njw))
                                       {
                                           sl.kind = ppflux::K_SAME;
                                           sl.n0   = fl2(lev, ni, nj, niw, njw);
                                       }
                                       else
                                       {
                                           const auto it = coarse_of.find(me * 4 + slot);
                                           if (it != coarse_of.end())
                                           {
                                               sl.kind  = ppflux::K_FINER;
                                               sl.n0    = RF[it->second].f0;
                                               sl.n1    = RF[it->second].f1;
                                               sl.nslot = RF[it->second].slot_f;
                                           }
                                           else if (lev > 0 && is_leaf(lev - 1, niw >> 1, njw >> 1))
                                           {
                                               sl.kind = ppflux::K_COARSER;
                                               sl.n0   = fl2(lev - 1, ni >> 1, nj >> 1, niw >> 1, njw >> 1);
                                           }
                                       }
                                   }
                                   if (sl.kind == ppflux::K_NONE || sl.n0 < 0 || (sl.kind == ppflux::K_FINER && sl.n1 < 0))
                                   {
                                       sl.kind = ppflux::K_NONE;
                                       ++missing;
                                   }
                                   topo.push_back(sl);
                               }
                           });
}

// Limit the four faces of leaf number k (flat index fl,
// width h) for this stage; Xg[slot][g][v] as in pass C (global frame, Gauss-
// weighted). A fired face gets Xg[slot][g] = w_g * X** (sum_g w_g = 1, so the
// update consumes exactly X**); an untriggered face keeps its value.
inline void ppf_apply(const PPFCtx& P, std::size_t k, std::size_t fl, double h, int stage, double tau, const Config& c, FluxReg& FR,
                      double (&Xg)[4][NGAUSS_MAX][NC])
{
    if ((k + 1) * 4 > P.topo->size())
    {
        ++ppflux::g.missing; // topology out of step with the mesh: never limit blindly
        return;
    }
    const std::vector<double>& qn = *P.qn;
    const double*              U  = &qn[fl * NC];
    bool                       hit = false;
    for (int slot = 0; slot < 4; ++slot)
    {
        const ppflux::Slot& sl    = (*P.topo)[k * 4 + static_cast<std::size_t>(slot)];
        const int           d     = (slot < 2) ? 0 : 1;
        const bool          own_A = (slot == SLOT_XHI || slot == SLOT_YHI); // this cell is the lower/left side
        double              Xl[NC];
        bool                fired = false;
        if (sl.kind == ppflux::K_NONE)
        {
            continue;
        }
        if (sl.kind == ppflux::K_FINER)
        {
            // coarse side: each fine half face limited exactly as its fine cell does, then the mean
            const double hf = 0.5 * h;
            double       Xs[2][NC];
            bool         f2[2] = {false, false};
            for (int m = 0; m < 2; ++m)
            {
                const long long nf = (m == 0) ? sl.n0 : sl.n1;
                double          Xk[NC];
                ppf_net_face(FR, static_cast<std::size_t>(nf), sl.nslot, stage, c, Xk);
                const double* Uf = &qn[static_cast<std::size_t>(nf) * NC];
                f2[m]            = own_A ? ppflux::limit_face(Xk, U, h, true, Uf, hf, true, tau, d, true, Xs[m])
                                         : ppflux::limit_face(Xk, Uf, hf, true, U, h, true, tau, d, false, Xs[m]);
                if (!f2[m])
                {
                    for (std::size_t v = 0; v < NC; ++v)
                    {
                        Xs[m][v] = Xk[v];
                    }
                }
            }
            fired = f2[0] || f2[1];
            if (fired)
            {
                for (std::size_t v = 0; v < NC; ++v)
                {
                    Xl[v] = 0.5 * (Xs[0][v] + Xs[1][v]);
                }
            }
        }
        else
        {
            double X[NC];
            for (std::size_t v = 0; v < NC; ++v)
            {
                X[v] = 0.0;
            }
            for (int g = 0; g < c.gausspoint; ++g)
            {
                for (std::size_t v = 0; v < NC; ++v)
                {
                    X[v] += Xg[slot][g][v];
                }
            }
            const double* Un  = &qn[static_cast<std::size_t>(sl.n0) * NC];
            const double  hn  = (sl.kind == ppflux::K_COARSER) ? 2.0 * h : h;
            const bool    act = (sl.kind != ppflux::K_BDRY);
            // counted once: by the lower/left side, or by this cell when the other side is a boundary ghost
            fired = own_A ? ppflux::limit_face(X, U, h, true, Un, hn, act, tau, d, true, Xl)
                          : ppflux::limit_face(X, Un, hn, act, U, h, true, tau, d, !act, Xl);
        }
        if (fired)
        {
            hit = true;
            for (int g = 0; g < c.gausspoint; ++g)
            {
                for (std::size_t v = 0; v < NC; ++v)
                {
                    Xg[slot][g][v] = c.gauss_weight[g] * Xl[v];
                }
            }
        }
    }
    if (hit)
    {
        ++ppflux::g.cells_hit;
    }
}
} // namespace
