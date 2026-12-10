// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Interlevel prediction (paper Eq. (11), five-point tensor product, radius
// PRED_RADIUS = 2; Eq. (14), limited linear, Löhner in shock flows) with the
// positivity limiter of the prediction, in the two places samurai predicts:
// * new children of a refinement (pp_refine_op, through update_fields and
//   samurai's Adapt): the library prediction first, then Eq. (14) if on, then
//   the sibling theta;
// * the prediction ghosts of a ghost update (pp_ghost_op inside
//   pp_update_ghost_mr = samurai's update_ghost_mr with this operator): the
//   three siblings of each ghost are recomputed with the library formula
//   (predict_children), so the ghost gets the theta its sibling group would
//   get at refinement.
// A group the limiter does not touch keeps the library's value. The detail
// computation inside samurai's own Adapt::harten (periodic cases) keeps the
// library's unlimited ghosts: details are not states.

#pragma once

#include "positivity.hpp"

namespace
{
// The four children (kx + 2 ky) of parent (lp, px, py), computed with the
// library's own formula (numeric/prediction.hpp, prediction_op, dest_on_level
// = false): stencil loop y outer / x inner (static_nested_loop), coefficient
// (1 * c[kx][sx]) * c[ky][sy], accumulation from 0 in that order.
template <std::size_t R, class Mesh>
inline void predict_children(const Mesh& mesh, const double* d, std::size_t lp, long long px, long long py, double C[4][NC])
{
    constexpr std::size_t order = 2 * R + 1;
    const std::array<std::array<double, order>, 2> cf = {
        {samurai::prediction_coefficients<R>(0, 0).c, samurai::prediction_coefficients<R>(1, 0).c}
    };
    for (int k = 0; k < 4; ++k)
    {
        for (std::size_t n = 0; n < NC; ++n)
        {
            C[k][n] = 0.0;
        }
    }
    for (std::size_t sy = 0; sy < order; ++sy)
    {
        for (std::size_t sx = 0; sx < order; ++sx)
        {
            using vt          = typename Mesh::interval_t::value_t;
            const auto    idx = mesh.get_index(lp,
                                            static_cast<vt>(px - static_cast<long long>(R) + static_cast<long long>(sx)),
                                            static_cast<vt>(py - static_cast<long long>(R) + static_cast<long long>(sy)));
            const double* s   = d + static_cast<std::size_t>(idx) * NC;
            for (std::size_t n = 0; n < NC; ++n)
            {
                for (int k = 0; k < 4; ++k)
                {
                    double coeff = 1.;
                    coeff *= cf[static_cast<std::size_t>(k & 1)][sx];
                    coeff *= cf[static_cast<std::size_t>(k >> 1)][sy];
                    C[k][n] += s[n] * coeff;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Eq. (14): limited linear interpolation, used instead of Eq. (11) only with
// the Löhner indicator in flows with shocks (shock tube, double Mach
// reflection). Harten MR keeps Eq. (11), whose threshold bounds the prediction
// error wherever a coarse leaf remains; the Löhner indicator gives no such
// bound and may put a coarse/fine interface next to a shock, so its new
// leaves, prediction ghosts and transfer-guard fills use conservative linear
// interpolation as AMR codes for shock problems do (AMReX cell_cons_interp,
// MPI-AMRVAC, Athena++). Transcription of AMReX
// mf_cell_cons_lin_interp_mcslope + _interp (AMReX_MFInterp_2D_C.H:140-207):
// MC slopes per conserved component, scaled so that u +- |sx|/4 +- |sy|/4
// stays inside the 3x3 coarse min/max; the children average to the parent.
// Order: library prediction, this replacement, positivity limiter, write-back.
// ----------------------------------------------------------------------------
namespace linterp
{
enum Site : int
{
    S_REFINE = 0, // new children made by update_fields / Adapt (pp_refine_op)
    S_GHOST  = 1, // cross-level prediction ghosts (pp_ghost_op)
    S_GUARD  = 2  // transfer-guard answers (tguard)
};
struct State
{
    bool               on        = false;     // true with the Löhner indicator in flows with shocks
    unsigned long long groups[3] = {0, 0, 0}; // sibling groups interpolated, per site
};
static State g;

// The four children (kx + 2 ky) of coarse cell (lp, px, py) by limited linear interpolation.
template <class Mesh>
inline void low_children(const Mesh& mesh, const double* d, std::size_t lp, long long px, long long py,
                         double C[4][NC])
{
    using vt = typename Mesh::interval_t::value_t;
    const double* U[3][3]; // U[joff + 1][ioff + 1] = coarse cell (px + ioff, py + joff)
    for (int joff = -1; joff <= 1; ++joff)
    {
        for (int ioff = -1; ioff <= 1; ++ioff)
        {
            const auto idx       = mesh.get_index(lp, static_cast<vt>(px + ioff), static_cast<vt>(py + joff));
            U[joff + 1][ioff + 1] = d + static_cast<std::size_t>(idx) * NC;
        }
    }
    for (std::size_t n = 0; n < NC; ++n) // mf_cell_cons_lin_interp_mcslope, one component
    {
        const double u0 = U[1][1][n];
        double       sx = 0.0, sy = 0.0;
        {
            const double dc = 0.5 * (U[1][2][n] - U[1][0][n]);
            const double df = 2.0 * (U[1][2][n] - u0);
            const double db = 2.0 * (u0 - U[1][0][n]);
            sx              = (df * db >= 0.0) ? std::min(std::fabs(df), std::fabs(db)) : 0.0;
            sx              = std::copysign(1.0, dc) * std::min(sx, std::fabs(dc));
        }
        {
            const double dc = 0.5 * (U[2][1][n] - U[0][1][n]);
            const double df = 2.0 * (U[2][1][n] - u0);
            const double db = 2.0 * (u0 - U[0][1][n]);
            sy              = (df * db >= 0.0) ? std::min(std::fabs(df), std::fabs(db)) : 0.0;
            sy              = std::copysign(1.0, dc) * std::min(sy, std::fabs(dc));
        }
        double alpha = 1.0;
        if (sx != 0.0 || sy != 0.0)
        {
            double dumax = std::fabs(sx) * 1.0 / 4.0 + std::fabs(sy) * 1.0 / 4.0; // (ratio-1)/(2 ratio), ratio 2
            double umax  = u0;
            double umin  = u0;
            for (int joff = -1; joff <= 1; ++joff)
            {
                for (int ioff = -1; ioff <= 1; ++ioff)
                {
                    umin = std::min(umin, U[joff + 1][ioff + 1][n]);
                    umax = std::max(umax, U[joff + 1][ioff + 1][n]);
                }
            }
            dumax = dumax == 0.0 ? 1.0 : dumax;
            if (dumax * alpha > (umax - u0))
            {
                alpha = (umax - u0) / dumax;
            }
            if (dumax * alpha > (u0 - umin))
            {
                alpha = (u0 - umin) / dumax;
            }
        }
        const double slx = sx * alpha, sly = sy * alpha;
        for (int k = 0; k < 4; ++k) // mf_cell_cons_lin_interp: xoff, yoff = (i - 2 ic + 0.5)/2 - 0.5 = -+1/4
        {
            const double xoff = (static_cast<double>(k & 1) + 0.5) / 2.0 - 0.5;
            const double yoff = (static_cast<double>(k >> 1) + 0.5) / 2.0 - 0.5;
            C[k][n]           = u0 + xoff * slx + yoff * sly;
        }
    }
}

// With the Löhner indicator, replace the fifth-order children C of coarse cell (lp, px, py) by the linear ones.
template <class Mesh>
inline bool apply(const Mesh& mesh, const double* d, std::size_t lp, long long px, long long py, double C[4][NC], int site)
{
    if (!g.on)
    {
        return false;
    }
    low_children(mesh, d, lp, px, py, C);
    ++g.groups[site];
    return true;
}
} // namespace linterp

// refine: the library's prediction of the 2^d children, then the sibling theta.
template <std::size_t dim, class TInterval>
class pp_refine_op : public samurai::field_operator_base<dim, TInterval>
{
  public:
    INIT_OPERATOR(pp_refine_op)

    template <class DEST, class SRC>
    SAMURAI_INLINE void operator()(samurai::Dim<dim>, DEST& dest, const SRC& src) const
    {
        samurai::prediction_op<dim, interval_t>(level, i, index)(samurai::Dim<dim>{},
                                                                 dest,
                                                                 src,
                                                                 std::integral_constant<std::size_t, PRED_RADIUS>{},
                                                                 std::integral_constant<bool, true>{});
        const auto    jp = index[0];
        double*       dd = dest.data();
        const double* sd = src.data();
        for (auto ip = i.start; ip < i.end; ++ip)
        {
            const std::size_t ps = static_cast<std::size_t>(src.mesh().get_index(level, ip, jp));
            double            P[NC], C[4][NC];
            std::size_t       ch[4];
            for (std::size_t n = 0; n < NC; ++n)
            {
                P[n] = sd[ps * NC + n];
            }
            for (int k = 0; k < 4; ++k)
            {
                ch[k] = static_cast<std::size_t>(dest.mesh().get_index(level + 1, 2 * ip + (k & 1), 2 * jp + (k >> 1)));
                for (std::size_t n = 0; n < NC; ++n)
                {
                    C[k][n] = dd[ch[k] * NC + n];
                }
            }
            // Löhner: linear children after the library prediction, before positivity limiting.
            const bool switched = linterp::apply(src.mesh(), sd, level, static_cast<long long>(ip),
                                                 static_cast<long long>(jp), C, linterp::S_REFINE);
            ++ppred::g.groups_refine;
            bool fired = false;
            if (ppred::limit_siblings(C, P))
            {
                ++ppred::g.calls_refine;
                fired = true;
            }
            if (fired || switched)
            {
                for (int k = 0; k < 4; ++k)
                {
                    for (std::size_t n = 0; n < NC; ++n)
                    {
                        dd[ch[k] * NC + n] = C[k][n];
                    }
                }
            }
        }
    }
};

// ghosts: the library's prediction of each ghost, then its sibling group's theta.
template <std::size_t dim, class TInterval>
class pp_ghost_op : public samurai::field_operator_base<dim, TInterval>
{
  public:
    INIT_OPERATOR(pp_ghost_op)

    template <class Field>
    SAMURAI_INLINE void operator()(samurai::Dim<dim>, Field& f) const
    {
        samurai::prediction_op<dim, interval_t>(level, i, index)(samurai::Dim<dim>{},
                                                                 f,
                                                                 f,
                                                                 std::integral_constant<std::size_t, PRED_RADIUS>{},
                                                                 std::integral_constant<bool, false>{});
        const auto&     mesh = f.mesh();
        double*         d    = f.data();
        const long long jj   = static_cast<long long>(index[0]);
        const long long py   = jj >> 1;
        const int       ky   = static_cast<int>(jj & 1);
        long long       have_px = 0;
        bool            have    = false, fired = false, switched = false; // switched: Löhner linear interpolation
        double          C[4][NC], P[NC];
        for (auto ii = i.start; ii < i.end; ++ii)
        {
            const long long px = static_cast<long long>(ii) >> 1;
            const int       k  = static_cast<int>(static_cast<long long>(ii) & 1) + 2 * ky;
            const std::size_t gi = static_cast<std::size_t>(mesh.get_index(level, ii, index[0]));
            if (!have || px != have_px)
            {
                predict_children<PRED_RADIUS>(mesh, d, level - 1, px, py, C);
                using vt             = typename std::decay_t<decltype(mesh)>::interval_t::value_t;
                const std::size_t pi = static_cast<std::size_t>(mesh.get_index(level - 1, static_cast<vt>(px), static_cast<vt>(py)));
                for (std::size_t n = 0; n < NC; ++n)
                {
                    P[n] = d[pi * NC + n];
                }
                have    = true;
                have_px = px;
                // the library's value of THIS ghost must equal our recomputation
                for (std::size_t n = 0; n < NC; ++n)
                {
                    if (!(C[k][n] == d[gi * NC + n]) && (C[k][n] == C[k][n]))
                    {
                        ++ppred::g.replica_mismatch;
                        break;
                    }
                }
                // Shock switch after library prediction, before positivity limiting.
                switched = linterp::apply(mesh, d, level - 1, px, py, C, linterp::S_GHOST);
                fired    = ppred::limit_siblings(C, P);
            }
            else
            {
                // second ghost of the same parent row pair: C already limited;
                // the mismatch test is on the unlimited value, so recheck only
                // when nothing fired (C still the high-order prediction)
                if (!fired && !switched)
                {
                    for (std::size_t n = 0; n < NC; ++n)
                    {
                        if (!(C[k][n] == d[gi * NC + n]) && (C[k][n] == C[k][n]))
                        {
                            ++ppred::g.replica_mismatch;
                            break;
                        }
                    }
                }
            }
            ++ppred::g.ghosts;
            if (fired)
            {
                ++ppred::g.calls_ghost;
            }
            if (fired || switched) // Write the ghost when it is interpolated linearly or the positivity limiter fires.
            {
                for (std::size_t n = 0; n < NC; ++n)
                {
                    d[gi * NC + n] = C[k][n];
                }
            }
        }
    }
};

// samurai's default_prediction_fn with the refine op (update_fields, Adapt).
inline auto pp_prediction_fn = [](auto& new_field, const auto& old_field) // cppcheck-suppress constParameterReference
{
    return samurai::make_field_operator_function<pp_refine_op>(new_field, old_field);
};

// samurai::detail::update_ghost_mr_aggregated (algorithm/update_ghost_mr.hpp),
// one field, line for line; the ONLY change is the prediction operator.
template <class Field>
void pp_update_ghost_mr(Field& field)
{
    using mesh_id_t       = typename Field::mesh_t::mesh_id_t;
    auto&       mesh      = field.mesh();
    auto        max_level = mesh.max_level();
    std::size_t min_level = 0;

    for (std::size_t level = max_level + 1; level-- > min_level;)
    {
        samurai::detail::exchange_subdomains_merged(level, field);
        samurai::update_ghost_periodic(level, field);
        samurai::update_outer_ghosts(level, field);
        samurai::detail::exchange_subdomains_merged(level, field);
        samurai::update_ghost_periodic(level, field);

        if (level > min_level)
        {
            auto set_at_levelm1 = samurai::intersection(mesh[mesh_id_t::reference][level], mesh[mesh_id_t::proj_cells][level - 1])
                                      .on(level - 1);
            set_at_levelm1.apply_op(samurai::variadic_projection(field));
        }
    }

    for (std::size_t level = min_level + 1; level <= max_level; ++level)
    {
        auto pred_ghosts = samurai::difference(mesh[mesh_id_t::all_cells][level],
                                               samurai::union_(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::proj_cells][level]));
        auto expr = samurai::intersection(pred_ghosts, mesh.subdomain(level), mesh[mesh_id_t::all_cells][level - 1]).on(level);

        expr.apply_op(samurai::make_field_operator_function<pp_ghost_op>(field));
        samurai::detail::exchange_subdomains_merged(level, field);
        samurai::update_ghost_periodic(level, field);
    }

    field.ghosts_updated() = true;
}

// Every ghost update uses positivity-preserving prediction.
template <class Field>
inline void ghost_update(Field& q)
{
    pp_update_ghost_mr(q);
}

// The library field transfer uses the same prediction operator.
template <class Mesh, class Field>
inline void fields_update_raw(Mesh& new_mesh, Field& q)
{
    samurai::update_fields(pp_prediction_fn, new_mesh, q);
}
} // namespace
