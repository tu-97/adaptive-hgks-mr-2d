// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// One run: case, mesh, initial data, initial adaptation, the time loop and the
// end-of-run diagnostics.
//
// Time step (as gks2d-str): S2O4 with two stages (HGKS) or S1O2 with one stage
// (second-order GKS), each stage a single update from W^n. Before every stage:
// ghost update with the solver's prediction
// (prediction.hpp), then the solver's boundary fills (boundary.hpp; the
// prediction ghosts near a wall are therefore predicted before the boundary
// ghosts are refreshed), then the primitive copy `prim` with the positivity
// check. The CFL time step of step n+1 is computed from `prim` as the previous
// step left it -- the state at the start of its last stage (S2O4: W*, S1O2:
// W^n) -- as Get_CFL of the reference code does; only after an adaptation is
// `prim` rebuilt from W^n. Adaptation (every adapt_every steps) happens before the
// time step is computed.

#pragma once

#include "mr_adapt.hpp"
#include "output.hpp"

namespace
{
// Module state of this run (one run per process).
void init_run_state(const RunOpts& O, const Config& c)
{
    const double gamma = c.gas.gamma;
    ppred::g.gamma     = gamma;
    // Eq. (14) only with the Löhner indicator in flows with shocks (shock tube,
    // double Mach reflection); Löhner in the shear layer and Harten MR use Eq. (11).
    linterp::g.on   = (O.lo.on != 0) && (O.kind == CaseKind::VShock || O.kind == CaseKind::Dmr);
    ppflux::g.on    = (O.pp_flux != 0);
    ppflux::g.gamma = gamma;
    dmr::on         = (c.bc == BcKind::Dmr);
    dmr::bc_time    = 0.0;
    if (dmr::on)
    {
        dmr::set_states(gamma);
    }
}

template <class Field>
void advance(Field& q, const RunOpts& O, const CaseSetup& S, RunOut& R)
{
    const Config& c     = S.c;
    auto&         mesh  = q.mesh();
    const double  gamma = c.gas.gamma;
    const int     ng    = c.gausspoint;

    // ---- adaptation --------------------------------------------------------
    const bool                                do_adapt = (O.adapt != 0) && (R.lmin != R.lmax);
    std::optional<MrAdaptation<Field>>        mr;
    std::optional<LohnerAdaptation<Field>>    lo;
    if (do_adapt)
    {
        if (O.lo.on != 0)
        {
            lo.emplace(q, O, c);
        }
        else
        {
            mr.emplace(q, c, O.eps);
        }
    }
    R.detail_bc_active = (mr && mr->boundary_aware()) ? 1 : 0;
    auto adapt = [&]()
    {
        if (lo)
        {
            lo->adapt();
        }
        else
        {
            mr->adapt();
            R.eps_used = mr->eps_used();
        }
    };
    auto set_ic = [&]()
    {
        set_initial_condition(q, O, c);
    };
    if (do_adapt) // initial mesh, with the exact initial data on every adapted mesh
    {
        if (lo)
        {
            lo->initial(set_ic);
        }
        else
        {
            adapt();
            q.resize();
            set_ic();
        }
    }

    // ---- positivity floors: eps = min(1e-13, minimum of the initial leaves) --
    {
        double r0 = 1e300, p0 = 1e300;
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double* W = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   r0              = std::min(r0, W[0]);
                                   p0              = std::min(p0, ppred::pressure(W, gamma));
                               });
        r0                = par::min(r0);
        p0                = par::min(p0);
        ppred::g.eps_rho  = std::min(1e-13, r0);
        ppred::g.eps_p    = std::min(1e-13, p0);
        ppflux::g.eps_rho = ppred::g.eps_rho; // Hu-Adams-Shu 2013: the same floors
        ppflux::g.eps_p   = ppred::g.eps_p;
        std::printf("# %s%s on: eps_rho = %.6e, eps_p = %.6e (initial minima %.6e, %.6e)\n", "pp-predict ",
                    ppflux::g.on ? "pp-flux " : "", ppred::g.eps_rho, ppred::g.eps_p, r0, p0);
    }

    // ---- per-mesh data, rebuilt after every adaptation ----------------------
    std::vector<ppflux::Slot> ppf_topo; // flux limiter: face classes of every leaf
    std::vector<double>       ppf_qn;   // flux limiter: W^n incl. ghosts
    PPFCtx                    ppf_ctx;
    ppf_ctx.topo = &ppf_topo;
    ppf_ctx.qn   = &ppf_qn;
    std::vector<double>     q_old, prim;
    FluxReg                 FR;
    std::vector<RefluxFace> RF;
    StageDiag               D;
    RefluxMPI               RM;
    // The face-flux exchange field (MPI): resized after a mesh change only when
    // some coarse/fine face straddles a subdomain boundary.
    auto fx           = samurai::make_vector_field<double, NFX>("fx", mesh);
    bool flux_xchg_on = false;

    auto resize_all = [&]()
    {
        const std::size_t ntot = mesh.nb_cells();
        q_old.assign(ntot * NC, 0.0);
        prim.assign(ntot * NC, 0.0);
        FR.alloc(ntot, ng);
        build_reflux_faces(mesh, c.Lx, c.Ly, c.periodic, RF, RM);
        if (ppflux::g.on) // face classes of the new mesh (after RF)
        {
            ppf_build_topology(mesh, c.Lx, c.Ly, c.periodic, RF, ppf_topo, ppflux::g.missing);
        }
        // coarse/fine faces of this mesh over all ranks (each listed by the rank
        // of its coarse leaf), and of them those whose fine side is on another rank
        const long long n_faces = par::sum(static_cast<long long>(RF.size()));
        const long long n_cross = par::sum(RM.cross_faces);
        R.reflux_faces          = std::max(R.reflux_faces, n_faces);
        R.reflux_cross          = std::max(R.reflux_cross, n_cross);
        R.reflux_missing += RM.missing;
        R.reflux_unresolved += RM.unresolved;
        R.reflux_audit_faces += RM.audit_faces;
        if (R.reflux_bad_lvl < 0 && RM.first_bad_lvl >= 0)
        {
            R.reflux_bad_lvl = RM.first_bad_lvl;
            R.reflux_bad_i   = RM.first_bad_i;
            R.reflux_bad_j   = RM.first_bad_j;
            std::fprintf(stderr, "rank %d: UNRESOLVED leaf face at level %d, cell (%lld,%lld) -- a coarse/fine face no rank accounts for\n",
                         par::rank(), RM.first_bad_lvl, RM.first_bad_i, RM.first_bad_j);
        }
#ifdef SAMURAI_WITH_MPI
        // global decision: the exchange is collective over the neighbourhood
        flux_xchg_on = (par::size() > 1) && (n_cross > 0);
        if (flux_xchg_on)
        {
            fx.resize();
            fx.fill(0.0); // the exchange also carries cells pass A never writes
        }
#endif
    };
    resize_all();

    const std::function<void(int)> flux_xchg_fn = [&](int stage)
    {
#ifdef SAMURAI_WITH_MPI
        exchange_flux_ghosts(FR, fx, mesh, RM.remote_cells, stage, ng);
#else
        (void) stage;
#endif
    };

    // primitive copy of the leaves and the positivity check; global answer, so
    // that all ranks stop at the same stage
    bool prim_local_ok = true;
    auto write_prim    = [&]() -> bool
    {
        bool ok = true;
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const std::size_t fl = static_cast<std::size_t>(cell.index);
                                   double*           P  = &prim[fl * NC];
                                   hgks2d::convar_to_primvar_2d(P, q.data() + fl * NC, gamma);
                                   if (P[0] < 0 || P[3] < 0 || std::isnan(P[0]) || std::isnan(P[3]))
                                   {
                                       ok = false;
                                   }
                               });
        prim_local_ok = ok;
        return par::all(ok);
    };
    if (!write_prim())
    {
        std::fprintf(stderr, "the initial state is not positive!\n");
        std::exit(2);
    }

    // ---- conservation bookkeeping -------------------------------------------
    auto conserved_sums = [&](std::array<double, NC>& s)
    {
        s = {0.0, 0.0, 0.0, 0.0};
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double  a = mesh.cell_length(cell.level) * mesh.cell_length(cell.level);
                                   const double* p = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   for (std::size_t v = 0; v < NC; ++v)
                                   {
                                       s[v] += a * p[v];
                                   }
                               });
        for (std::size_t v = 0; v < NC; ++v)
        {
            s[v] = par::sum(s[v]);
        }
    };
    auto l1_sums = [&](std::array<double, NC>& a)
    {
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double  ar = mesh.cell_length(cell.level) * mesh.cell_length(cell.level);
                                   const double* p  = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   for (std::size_t v = 0; v < NC; ++v)
                                   {
                                       a[v] += ar * std::fabs(p[v]);
                                   }
                               });
    };
    std::array<double, NC> tot0{}, tot1{};
    conserved_sums(tot0);
    std::array<double, NC> bacc{0.0, 0.0, 0.0, 0.0}; // what left through the physical boundary (per rank)

    // output_times: the k-th timed dump is <tag>_t<token>.bin, with the
    // conservation history line cons_hist (bred = the boundary flux already
    // summed over the ranks). Collective.
    const bool timed_dumps = !O.dump_times.empty();
    auto       timed_path  = [&](std::size_t k)
    {
        return O.dump.substr(0, O.dump.size() - 4) + "_t" + O.dump_times_s[k] + ".bin";
    };
    std::size_t next_td   = 0;
    auto        cons_hist = [&](const std::array<double, NC>& bred, double tt)
    {
        std::array<double, NC> tc{}, al{};
        conserved_sums(tc);
        l1_sums(al);
        double ab[NC], rl[NC], r1[NC];
        for (std::size_t v = 0; v < NC; ++v)
        {
            al[v] = par::sum(al[v]);
            ab[v] = std::fabs(tc[v] - tot0[v] - bred[v]);
            rl[v] = ab[v] / std::max(1e-300, std::fabs(tot0[v]));
            r1[v] = ab[v] / std::max(1e-300, al[v]);
        }
        std::printf("cons_hist t=%.17g abs: %.9e %.9e %.9e %.9e rel: %.9e %.9e %.9e %.9e rel_l1: %.9e %.9e %.9e %.9e\n", tt, ab[0], ab[1],
                    ab[2], ab[3], rl[0], rl[1], rl[2], rl[3], r1[0], r1[1], r1[2], r1[3]);
    };

    // ---- time loop -----------------------------------------------------------
    BdryFillStats      SBS; // the per-stage side-ghost refresh
    double             t        = 0.0;
    long long          nstep    = 0;
    double             dt_first = 0.0;
    unsigned long long corner_fixed = 0;
    unsigned long long cell_updates = 0;
    const auto         wall0        = std::chrono::steady_clock::now();

    while (t < c.tstop)
    {
        if (do_adapt && nstep > 0 && (nstep % O.adapt_every == 0))
        {
            dmr::bc_time   = t;     // the top ghosts describe the state at t
            tguard::g.step = nstep; // step label of the transfer-guard records
            adapt();
            resize_all();
            write_prim(); // the indices changed: rebuild the primitive copy from W^n
        }

        // dt as the reference Get_CFL (both directions, same conditional form),
        // from `prim`; the smallest over the whole field
        double dt = mesh.cell_length(mesh.min_level());
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double  hc = mesh.cell_length(cell.level);
                                   const double* P  = &prim[static_cast<std::size_t>(cell.index) * NC];
                                   dt               = dtx_update(dt, hc, c.CFL, P[0], P[1], P[2], P[3], c.gas);
                                   dt               = dtx_update(dt, hc, c.CFL, P[0], P[1], P[2], P[3], c.gas);
                               });
        dt = par::min(dt);
        if (t + dt > c.tstop)
        {
            dt = c.tstop - t + 1e-16;
        }
        // land exactly on the next output time below t_stop; times equal to
        // t_stop are written after the loop from the final state
        bool dump_now = false;
        if (timed_dumps && next_td < O.dump_times.size() && O.dump_times[next_td] < c.tstop && t + dt >= O.dump_times[next_td])
        {
            dt       = O.dump_times[next_td] - t;
            dump_now = true;
        }
        if (nstep == 0)
        {
            dt_first = dt;
        }

        {
            const double*     s    = q.data();
            const std::size_t ntot = mesh.nb_cells() * NC;
            for (std::size_t k = 0; k < ntot; ++k)
            {
                q_old[k] = s[k];
            }
        }

        double bl[NC] = {0.0, 0.0, 0.0, 0.0};
        for (int stage = 0; stage < c.stages; ++stage)
        {
            dmr::bc_time = (stage == 0) ? t : (t + 0.5 * dt); // the second stage evaluates W* = W(t + dt/2)
            ghost_update(q);
            if (!c.periodic)
            {
                fill_bdry_ghosts_bc(q, c.Lx, c.Ly, c.bc, SBS, 1);
                fix_corner_ghosts(q, c.Lx, c.Ly, corner_fixed, c.bc == BcKind::Wall);
            }
            if (!write_prim())
            {
                report_blowup(q, prim, prim_local_ok, O, nstep, stage, t, dt, R.scaling, gamma);
            }
            const bool last = (stage == c.stages - 1);
            if (ppflux::g.on && stage == 0)
            {
                // flux limiter: W^n on every cell incl. the ghosts just filled, and
                // the global wave speeds of Eq. (12) (per axis, max over the leaves)
                const double*     s    = q.data();
                const std::size_t ntot = mesh.nb_cells() * NC;
                ppf_qn.assign(s, s + ntot);
                double ax = 0.0, ay = 0.0;
                samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                                       [&](auto& cell)
                                       {
                                           const double* W  = s + static_cast<std::size_t>(cell.index) * NC;
                                           const double  pr = ppflux::press(W, gamma);
                                           const double  cs = std::sqrt(std::max(0.0, gamma * pr / W[0]));
                                           ax               = std::max(ax, std::fabs(W[1] / W[0]) + cs);
                                           ay               = std::max(ay, std::fabs(W[2] / W[0]) + cs);
                                       });
                ppflux::g.alpha[0] = par::max(ax);
                ppflux::g.alpha[1] = par::max(ay);
            }
            one_stage(q, q_old, FR, stage, dt, c, D, RF, (last && !c.periodic) ? bl : nullptr, flux_xchg_on ? &flux_xchg_fn : nullptr,
                      ppflux::g.on ? &ppf_ctx : nullptr);
        }
        for (std::size_t v = 0; v < NC; ++v)
        {
            bacc[v] += bl[v];
        }

        cell_updates += static_cast<unsigned long long>(mesh.nb_cells(samurai::MRMeshId::cells));
        t += dt;
        ++nstep;
        if (dump_now) // collective (rank 0 gathers)
        {
            const std::string p   = timed_path(next_td);
            const std::size_t nrc = dump_leaves(q, R.scaling, gamma, t, p);
            std::printf("wrote %s (%zu leaves, step %lld, t = %.17g)\n", p.c_str(), nrc, nstep, t);
            std::array<double, NC> bred{};
            for (std::size_t v = 0; v < NC; ++v)
            {
                bred[v] = par::sum(bacc[v]); // copy: bacc stays per-rank for the end-of-run sum
            }
            cons_hist(bred, t);
            ++next_td;
        }
        if (O.max_steps > 0 && nstep >= O.max_steps)
        {
            break;
        }
        if (!std::isfinite(t))
        {
            break;
        }
    }
    const double wall = par::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count());
    cell_updates      = par::sum(cell_updates);

    // ---- conservation: change of the totals minus what left through the boundary
    for (std::size_t v = 0; v < NC; ++v)
    {
        bacc[v] = par::sum(bacc[v]);
    }
    conserved_sums(tot1);
    {
        std::array<double, NC> a{};
        l1_sums(a);
        for (std::size_t v = 0; v < NC; ++v)
        {
            R.abs_tot[v] = par::sum(a[v]);
        }
    }

    // ---- counters, reduced over the ranks ------------------------------------
    R.steps    = nstep;
    R.t_final  = t;
    R.dt_first = dt_first;
    R.wall     = wall;
    R.D        = D;
    R.D.foot_x_short         = par::sum(R.D.foot_x_short);
    R.D.foot_y_short         = par::sum(R.D.foot_y_short);
    R.D.foot_x_missing       = par::sum(R.D.foot_x_missing);
    R.D.foot_y_missing       = par::sum(R.D.foot_y_missing);
    R.D.reflux_applied       = par::sum(R.D.reflux_applied);
    R.D.reflux_max_jump      = par::max(R.D.reflux_max_jump);
    R.D.reflux_fstar_skipped = par::sum(R.D.reflux_fstar_skipped);
    R.D.reflux_fstar_jump    = par::max(R.D.reflux_fstar_jump);
    R.red_normal             = par::sum(g_red_normal.load());
    R.red_tang               = par::sum(g_red_tang.load());
    R.red_center             = par::sum(g_red_center.load());
    R.red_rhop               = par::sum(g_red_rhop.load());
    R.reflux_missing     = par::sum(R.reflux_missing);
    R.reflux_unresolved  = par::sum(R.reflux_unresolved);
    R.reflux_audit_faces = par::sum(R.reflux_audit_faces);
    if (lo)
    {
        R.LD                 = lo->diag; // calls: identical on every rank, not summed
        R.LD.refine_tagged   = par::sum(R.LD.refine_tagged);
        R.LD.coarsen_tagged  = par::sum(R.LD.coarsen_tagged);
        R.LD.buffer_tagged   = par::sum(R.LD.buffer_tagged);
        R.LD.parents_refined = par::sum(R.LD.parents_refined);
        R.LD.families_merged = par::sum(R.LD.families_merged);
        R.LD.band_leaves     = par::sum(R.LD.band_leaves);
        R.LD.lo_missing      = par::sum(R.LD.lo_missing);
        R.LD.sib_absent      = par::sum(R.LD.sib_absent);
        R.LD.jump_blocked    = par::sum(R.LD.jump_blocked);
        R.LD.above_lmin      = par::sum(R.LD.above_lmin);
        R.LD.par_eval        = par::sum(R.LD.par_eval);
        R.LD.par_missing     = par::sum(R.LD.par_missing);
        R.LD.par_feature     = par::sum(R.LD.par_feature);
        R.LD.par_blocked     = par::sum(R.LD.par_blocked);
        if (!c.periodic)
        {
            R.LD.bdry_written    = lo->fill.written; // each band position once per pass (boundary.hpp)
            R.LD.bdry_src_absent = par::sum(lo->fill.src_absent);
        }
    }
    R.corner_fixed    = par::sum(corner_fixed);
    R.h_fine          = mesh.cell_length(R.lmax);
    R.cell_updates    = cell_updates;
    R.mcups           = (wall > 0.0) ? static_cast<double>(cell_updates) / wall * 1e-6 : 0.0;
    R.leaves          = static_cast<long long>(par::sum_sz(mesh.nb_cells(samurai::MRMeshId::cells)));
    R.leaves_rank_max = static_cast<long long>(par::max(static_cast<double>(mesh.nb_cells(samurai::MRMeshId::cells))));
    R.leaves_rank_min = static_cast<long long>(par::min(static_cast<double>(mesh.nb_cells(samurai::MRMeshId::cells))));
    R.ranks           = par::size();
    R.per_level.assign(R.lmax + 2, 0);
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               R.per_level[cell.level]++;
                           });
    for (auto& v : R.per_level)
    {
        v = par::sum(v);
    }
    R.leaves_max = R.per_level[R.lmax];

    double rho_min = 1e300, p_min = 1e300;
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               double        P[4];
                               const double* W = q.data() + static_cast<std::size_t>(cell.index) * NC;
                               hgks2d::convar_to_primvar_2d(P, W, gamma);
                               rho_min = std::min(rho_min, P[0]);
                               p_min   = std::min(p_min, P[3]);
                           });
    R.rho_min = par::min(rho_min);
    R.p_min   = par::min(p_min);

    {
        const unsigned long long w  = par::sum(SBS.written);
        const unsigned long long lc = par::sum(SBS.leaf_checked);
        const unsigned long long lm = par::sum(SBS.leaf_mismatch);
        if (par::rank() == 0)
        {
            std::fprintf(stderr, "stage_bdry_fill: written=%llu leaf_checked=%llu leaf_mismatch=%llu\n", w, lc, lm);
        }
    }
    BdryFillStats DBS;
    if (mr && mr->boundary_aware())
    {
        DBS          = mr->fill;
        R.dbc_calls  = mr->calls; // identical on every rank
        R.dbc_sweeps = mr->sweeps;
    }
    reduce_boundary_census(DBS, R);

    for (std::size_t v = 0; v < NC; ++v)
    {
        R.cons_abs[v]    = std::fabs(tot1[v] - tot0[v] - bacc[v]);
        R.cons_rel[v]    = R.cons_abs[v] / std::max(1e-300, std::fabs(tot0[v]));
        R.cons_rel_l1[v] = R.cons_abs[v] / std::max(1e-300, R.abs_tot[v]);
    }

    error_norms(q, O, c, t, R);

    // ---- outputs ---------------------------------------------------------------
    {
        const std::size_t nrec = dump_leaves(q, R.scaling, gamma, t, O.dump);
        std::printf("wrote %s (%zu leaves)\n", O.dump.c_str(), nrec);
    }
    // output times equal to t_stop: the final state under the timed name (only
    // when the run reached t_stop, not after a max_steps stop)
    for (; timed_dumps && next_td < O.dump_times.size() && t >= c.tstop; ++next_td)
    {
        const std::string p   = timed_path(next_td);
        const std::size_t nrc = dump_leaves(q, R.scaling, gamma, t, p);
        std::printf("wrote %s (%zu leaves, step %lld, t = %.17g)\n", p.c_str(), nrc, nstep, t);
        cons_hist(bacc, t); // bacc was reduced over the ranks above
    }
    R.modules = module_fields();
}

RunOut run_one(const RunOpts& O)
{
    RunOut          R;
    const CaseSetup S = resolve_case(O);
    const Config&   c = S.c;
    init_run_state(O, c);
    const MeshLevels Lv = mesh_levels(O, c);
    R.ncells            = O.ncells;
    R.mu                = S.mu_eff;
    R.lmin              = Lv.lmin;
    R.lmax              = Lv.lmax;
    R.scaling           = Lv.scaling;

    const samurai::Box<double, DIM> box({c.xmin, c.ymin}, {c.xmax, c.ymax});
    auto                            config = samurai::mesh_config<DIM, PRED_RADIUS>()
                      .min_level(Lv.lmin)
                      .max_level(Lv.lmax)
                      .periodic(c.periodic)
                      .max_stencil_radius(RAD)
                      .scaling_factor(Lv.scaling);
    auto mesh = samurai::mra::make_mesh(box, config);
    {
        // the box must hold an exact number of finest cells (boundary fluxes and
        // corner ghosts index the domain by it)
        const double    h_chk  = mesh.cell_length(Lv.lmax);
        const long long Nx_chk = std::llround((c.xmax - c.xmin) / h_chk);
        const long long Ny_chk = std::llround((c.ymax - c.ymin) / h_chk);
        if (std::fabs((c.xmax - c.xmin) / h_chk - static_cast<double>(Nx_chk)) > 1e-9
            || std::fabs((c.ymax - c.ymin) / h_chk - static_cast<double>(Ny_chk)) > 1e-9)
        {
            throw std::runtime_error("the domain is not an exact number of finest cells");
        }
        std::printf("# domain %g x %g, finest %lld x %lld cells, h=%.17g, levels %zu..%zu\n", c.xmax - c.xmin, c.ymax - c.ymin, Nx_chk,
                    Ny_chk, h_chk, Lv.lmin, Lv.lmax);
    }
    if (O.two_level)
    {
        make_two_level_mesh(mesh, 0.5 * (c.xmin + c.xmax));
    }
    auto q = samurai::make_vector_field<double, NC>("q", mesh);
    q.resize();
    attach_boundary_conditions(q, c);
    set_initial_condition(q, O, c);
    advance(q, O, S, R);
    return R;
}
} // namespace
