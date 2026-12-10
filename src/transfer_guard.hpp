// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Transfer guard of the solver's own adaptation (boundary-aware Harten sweep,
// Löhner adaptation; samurai's Adapt of the periodic cases and the load
// balancer use samurai's transfers unchanged).
//
// samurai's update_fields can leave a new leaf unwritten when the data it
// needs sit on another rank. A marker field run through the same transfer
// identifies such leaves; every rank then answers every request it can from
// its OLD data (prediction from the old parent with the solver's prediction
// operator, copy of the same old leaf, or projection of four old children);
// the first answer in rank order is used. If the prediction stencil is not
// complete, the parent value is used (order 0) and counted. A leaf no rank can
// answer stops the run (exit 3). Up to 64 per-leaf records are printed.

#pragma once

#include "prediction.hpp"

namespace
{
namespace tguard
{
struct State
{
    long long          step     = -1; // nstep of the running adaptation (-1 = initial mesh build)
    unsigned long long calls = 0, acts = 0;
    unsigned long long unwritten = 0, unwritten_init = 0;
    unsigned long long f_pred = 0, f_copy = 0, f_proj = 0, f_order0 = 0, unfilled = 0;
    long long          first_step = -2, last_step = -2; // -2 = never acted
    int                printed      = 0;         // per-leaf lines printed so far (cap 64 per run)
};
static State g;

enum Fill : int
{
    F_NONE = 0,
    F_PRED = 1,
    F_COPY = 2,
    F_PROJ = 3,
    F_ORD0 = 4
};
inline const char* fill_name(int t)
{
    switch (t)
    {
        case F_PRED: return "predict";
        case F_COPY: return "copy";
        case F_PROJ: return "project";
        case F_ORD0: return "order0";
        default: return "NONE";
    }
}


// level of the first ancestor-or-self of (l,i,j) present in the plain cell array
// `ca` (-1 none, -9 no array)
template <class CA>
inline int anc_in(const CA* ca, std::size_t l, long long i, long long j, std::size_t lmin)
{
    if (ca == nullptr)
    {
        return -9;
    }
    for (std::size_t lv = l + 1; lv-- > lmin;)
    {
        const int sh = static_cast<int>(l - lv);
        if (flat_index((*ca)[lv], i >> sh, j >> sh) >= 0)
        {
            return static_cast<int>(lv);
        }
    }
    return -1;
}

constexpr std::size_t NQ = 4; // request record: level, i, j, reserved (zero)
constexpr std::size_t NA = 4 + NC; // answer record: req rank, req number, fill type, holding rank_pre_anc, NC values
constexpr std::size_t NR = 14; // per-leaf diagnostic record (long long)

// One solver-own transfer: q (on its old mesh) onto new_mesh. `pre` = this
// rank's cell array before make_graduation (diagnostics only), `raw` = the
// library transfer of q.
template <class Mesh, class Field, class CA, class Raw>
void transfer(Mesh& new_mesh, Field& q, const CA* pre, Raw&& raw)
{
    using mesh_id_t = typename Mesh::mesh_id_t;
    auto&     om    = q.mesh(); // OLD mesh: q is still on it
    const int me    = par::rank();
    ++g.calls;

    // (1) written-mask: the marker through the library transfer, same new mesh
    auto mk = samurai::make_scalar_field<double>("tg_mark", om);
    mk.fill(1.0);
    samurai::update_fields(new_mesh, mk);
    const double* md = mk.data();

    std::vector<long long>   rq;      // NQ per request
    std::vector<long long>   rq_at;   // new-layout flat index of the requested leaf
    unsigned long long n_unw = 0;
    samurai::for_each_cell(new_mesh[mesh_id_t::cells],
                           [&](auto& cell)
                           {
                               const long long   l  = static_cast<long long>(cell.level);
                               const long long   ci = static_cast<long long>(cell.indices[0]);
                               const long long   cj = static_cast<long long>(cell.indices[1]);
                               const std::size_t at = static_cast<std::size_t>(cell.index);
                               if (!(md[at] > 0.5))
                               {
                                   rq.push_back(l);
                                   rq.push_back(ci);
                                   rq.push_back(cj);
                                   rq.push_back(0);
                                   rq_at.push_back(static_cast<long long>(at));
                                   ++n_unw;
                                   return;
                               }
                           });
    const unsigned long long tot_unw = par::sum(n_unw);
    if (tot_unw == 0)
    {
        raw(); // apply the library transfer
        return;
    }
    ++g.acts;
    if (g.step >= 0)
    {
        if (g.first_step == -2)
        {
            g.first_step = g.step;
        }
        g.last_step = g.step;
    }
    if (g.step >= 0)
    {
        g.unwritten += n_unw;
    }
    else
    {
        g.unwritten_init += n_unw;
    }

    // (2) every rank answers every request it can, from its OLD data
    std::vector<long long> all_rq;
    std::vector<int>       cnt, dsp;
    par::allgather_v(rq, all_rq, cnt, dsp);
    const double*     qd   = q.data();
    const std::size_t lmin = om.min_level();
    std::vector<double> ans;
    for (int r = 0; r < par::size(); ++r)
    {
        const std::size_t nreq = static_cast<std::size_t>(cnt[static_cast<std::size_t>(r)]) / NQ;
        for (std::size_t k = 0; k < nreq; ++k)
        {
            const long long* Q  = &all_rq[static_cast<std::size_t>(dsp[static_cast<std::size_t>(r)]) + NQ * k];
            const std::size_t l = static_cast<std::size_t>(Q[0]);
            const long long   i = Q[1], j = Q[2];
            int               type = F_NONE;
            double            v[NC];
            const long long   fc = flat_index(om[mesh_id_t::cells][l], i, j);
            long long         fp = -1;
            if (fc >= 0) // the cell itself an old leaf here: copy
            {
                type = F_COPY;
                for (std::size_t n = 0; n < NC; ++n)
                {
                    v[n] = qd[static_cast<std::size_t>(fc) * NC + n];
                }
            }
            else if (l >= 1 && (fp = flat_index(om[mesh_id_t::cells][l - 1], i >> 1, j >> 1)) >= 0) // parent an old leaf here
            {
                const long long px = i >> 1, py = j >> 1;
                const long long R  = static_cast<long long>(PRED_RADIUS);
                bool            full = true;
                for (long long sy = -R; sy <= R && full; ++sy)
                {
                    for (long long sx = -R; sx <= R; ++sx)
                    {
                        if (flat_index(om[mesh_id_t::reference][l - 1], px + sx, py + sy) < 0)
                        {
                            full = false;
                            break;
                        }
                    }
                }
                double P[NC], C[4][NC];
                for (std::size_t n = 0; n < NC; ++n)
                {
                    P[n] = qd[static_cast<std::size_t>(fp) * NC + n];
                }
                if (full)
                {
                    predict_children<PRED_RADIUS>(om, qd, l - 1, px, py, C);
                    linterp::apply(om, qd, l - 1, px, py, C, linterp::S_GUARD); // as in pp_refine_op
                    ++ppred::g.groups_refine; // sibling theta after the prediction
                    if (ppred::limit_siblings(C, P))
                    {
                        ++ppred::g.calls_refine;
                    }
                    type = F_PRED;
                }
                else
                {
                    for (int kk = 0; kk < 4; ++kk)
                    {
                        for (std::size_t n = 0; n < NC; ++n)
                        {
                            C[kk][n] = P[n];
                        }
                    }
                    type = F_ORD0;
                }
                const int kc = static_cast<int>(i & 1) + 2 * static_cast<int>(j & 1);
                for (std::size_t n = 0; n < NC; ++n)
                {
                    v[n] = C[kc][n];
                }
            }
            else // children: >= 1 an old leaf here, all four in the old reference here (the library
                 // projection reads them from the reference too, update_fields.hpp:53); projection formula
            {
                long long f4[4];
                bool      all4  = true;
                int       nleaf = 0;
                for (int b = 0; b < 2 && all4; ++b)
                {
                    for (int a = 0; a < 2; ++a)
                    {
                        f4[a + 2 * b] = flat_index(om[mesh_id_t::reference][l + 1], 2 * i + a, 2 * j + b);
                        if (f4[a + 2 * b] < 0)
                        {
                            all4 = false;
                            break;
                        }
                        nleaf += (flat_index(om[mesh_id_t::cells][l + 1], 2 * i + a, 2 * j + b) >= 0) ? 1 : 0;
                    }
                }
                if (all4 && nleaf > 0)
                {
                    constexpr double inv = 1.0 / static_cast<double>(1ULL << DIM);
                    for (std::size_t n = 0; n < NC; ++n)
                    {
                        double s = 0.0;
                        s += qd[static_cast<std::size_t>(f4[0]) * NC + n] + qd[static_cast<std::size_t>(f4[1]) * NC + n];
                        s += qd[static_cast<std::size_t>(f4[2]) * NC + n] + qd[static_cast<std::size_t>(f4[3]) * NC + n];
                        v[n] = s * inv;
                    }
                    type = F_PROJ;
                }
            }
            if (type == F_NONE)
            {
                continue;
            }
            ans.push_back(static_cast<double>(r));
            ans.push_back(static_cast<double>(k));
            ans.push_back(static_cast<double>(type));
            // Holding rank: ancestor-or-self of the answered
            // old leaf in THIS rank's pre-graduation cells
            const std::size_t la = (type == F_PRED || type == F_ORD0) ? l - 1 : l;
            const long long   ia = (type == F_PRED || type == F_ORD0) ? (i >> 1) : i;
            const long long   ja = (type == F_PRED || type == F_ORD0) ? (j >> 1) : j;
            ans.push_back(static_cast<double>(anc_in(pre, la, ia, ja, lmin)));
            for (std::size_t n = 0; n < NC; ++n)
            {
                ans.push_back(v[n]);
            }
        }
    }
    std::vector<double> all_ans;
    std::vector<int>    acnt, adsp;
    par::allgather_v(ans, all_ans, acnt, adsp);

    // (3) pick my answers (first responder in rank order)
    const std::size_t nmine = rq_at.size();
    std::vector<int>    got_type(nmine, F_NONE), got_owner(nmine, -1), got_opre(nmine, -1);
    std::vector<double> got_v(nmine * NC, 0.0);
    for (std::size_t a = 0; a + NA <= all_ans.size(); a += NA)
    {
        if (static_cast<int>(all_ans[a]) != me)
        {
            continue;
        }
        const std::size_t k = static_cast<std::size_t>(all_ans[a + 1]);
        if (k >= nmine || got_type[k] != F_NONE)
        {
            continue;
        }
        got_type[k] = static_cast<int>(all_ans[a + 2]);
        got_opre[k] = static_cast<int>(all_ans[a + 3]);
        for (int r = 0; r < par::size(); ++r) // holding rank = the rank whose answer block holds this record
        {
            const std::size_t b0 = static_cast<std::size_t>(adsp[static_cast<std::size_t>(r)]);
            const std::size_t b1 = b0 + static_cast<std::size_t>(acnt[static_cast<std::size_t>(r)]);
            if (a >= b0 && a < b1)
            {
                got_owner[k] = r;
                break;
            }
        }
        for (std::size_t n = 0; n < NC; ++n)
        {
            got_v[k * NC + n] = all_ans[a + 4 + n];
        }
    }

    // (4) transfer with the library, then fill any unwritten leaves
    raw();
    double*                d = q.data();
    std::vector<long long> rec; // NR per unwritten leaf (diagnostics)
    unsigned long long     unf = 0;
    for (std::size_t k = 0; k < nmine; ++k)
    {
        const std::size_t at = static_cast<std::size_t>(rq_at[k]);

        const long long   l  = rq[NQ * k], i = rq[NQ * k + 1], j = rq[NQ * k + 2];
        const std::size_t lz = static_cast<std::size_t>(l);
        const int         t  = got_type[k];
        if (t != F_NONE)
        {
            for (std::size_t n = 0; n < NC; ++n)
            {
                d[at * NC + n] = got_v[k * NC + n];
            }
            (t == F_PRED ? g.f_pred : t == F_COPY ? g.f_copy : t == F_PROJ ? g.f_proj : g.f_order0)++;
        }
        if (t == F_NONE)
        {
            ++unf;
        }
        // Transfer ancestry diagnostics
        const long long gi = i >> 2, gj = j >> 2;
        int             gk = 0, gee = 0;
        if (lz >= 2)
        {
            for (int b = 0; b < 2; ++b)
            {
                for (int a = 0; a < 2; ++a)
                {
                    const bool hit = flat_index(om[mesh_id_t::cells][lz - 1], 2 * gi + a, 2 * gj + b) >= 0;
                    gk += hit ? 1 : 0;
                    gee += (hit && a == 0 && b == 0) ? 1 : 0;
                }
            }
        }
        const long long f[NR] = {g.step,
                                 me,
                                 l,
                                 i,
                                 j,
                                 t,
                                 got_owner[k],
                                 (lz >= 1 && flat_index(om[mesh_id_t::cells][lz - 1], i >> 1, j >> 1) >= 0) ? 1 : 0,
                                 (lz >= 1 && flat_index(om[mesh_id_t::reference][lz - 1], i >> 1, j >> 1) >= 0) ? 1 : 0,
                                 flat_index(om[mesh_id_t::reference][lz], i, j) >= 0 ? 1 : 0,
                                 anc_in(pre, lz, i, j, lmin),
                                 gk,
                                 gee,
                                 got_opre[k]};
        rec.insert(rec.end(), f, f + NR);
    }
    g.unfilled += unf;
    // (5) records: gathered to every rank, printed by rank 0 (deterministic order)
    std::vector<long long> all_rec;
    std::vector<int>       rcnt, rdsp;
    par::allgather_v(rec, all_rec, rcnt, rdsp);
    unsigned long long ty[5] = {0, 0, 0, 0, 0};
    for (std::size_t a = 0; a + NR <= all_rec.size(); a += NR)
    {
        ty[std::clamp<long long>(all_rec[a + 5], 0, 4)]++;
    }
    if (me == 0)
    {
        std::printf("# tguard ACT step=%lld unwritten=%llu predict=%llu copy=%llu project=%llu order0=%llu unfilled=%llu\n",
                    g.step, tot_unw, ty[F_PRED], ty[F_COPY], ty[F_PROJ], ty[F_ORD0], ty[F_NONE]);
        for (std::size_t a = 0; a + NR <= all_rec.size() && g.printed < 64; a += NR, ++g.printed)
        {
            const long long* F = &all_rec[a];
            std::printf("# tguard leaf step=%lld rank=%lld level=%lld i=%lld j=%lld fill=%s owner=%lld par_leaf_local=%lld "
                        "par_ref_local=%lld cell_ref_local=%lld pre_anc=%lld gp_kids_local=%lld gp_ee_local=%lld owner_pre_anc=%lld\n",
                        F[0], F[1], F[2], F[3], F[4], fill_name(static_cast<int>(F[5])), F[6], F[7], F[8], F[9], F[10], F[11], F[12],
                        F[13]);
        }
        std::fflush(stdout);
    }
    if (ty[F_NONE] > 0)
    {
        if (me == 0)
        {
            std::fprintf(stderr, "transfer guard: UNFILLED at step %lld (%llu unwritten new leaves, %llu without an answer) -- exit 3\n",
                         g.step, tot_unw, ty[F_NONE]);
            std::fflush(stderr);
        }
        std::fflush(stdout);
        std::exit(3);
    }
}
} // namespace tguard

// Every update_fields of the solver's own adaptation sweeps goes through the
// transfer guard.
template <class Mesh, class Field, class CA>
inline void fields_update(Mesh& new_mesh, Field& q, const CA* pre)
{
    tguard::transfer(new_mesh,
                     q,
                     pre,
                     [&]()
                     {
                         fields_update_raw(new_mesh, q);
                     });
}
} // namespace
