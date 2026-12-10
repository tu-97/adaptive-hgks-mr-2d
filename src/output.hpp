// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Output of one run: the leaf dump (.bin + .uv), the run record (.json), the
// counters of every module as JSON fields, and the stdout summary.
//
// Leaf dump SAMLEAF1 (read by post/leaf_io.py): magic "SAMLEAF1", int32
// version 1, int32 n, int32 max level, int32 0, double box length, double
// time, then lev[n], i[n], j[n] (int32), rho[n], p[n] (double); records sorted
// by (level, j, i). Under MPI rank 0 gathers and sorts.
//
// Every counter below is reduced over the ranks (par::) before it is written;
// all ranks call these functions (collectives), rank 0 writes the files.

#pragma once

#include "lohner.hpp"

namespace
{
// --------------------------------------------------------------- leaf dump --
template <class Field>
std::size_t dump_leaves(const Field& q, double Lbox, double gam, double t, const std::string& path)
{
    using mesh_t     = typename Field::mesh_t;
    using mesh_id_t  = typename mesh_t::mesh_id_t;
    const auto& mesh = q.mesh();
    std::vector<std::int32_t> lev, ii, jj;
    std::vector<double>       rho, prs, uu, vv;
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cell)
                           {
                               const double* p = q.data() + static_cast<std::size_t>(cell.index) * NC;
                               lev.push_back(static_cast<std::int32_t>(cell.level));
                               ii.push_back(static_cast<std::int32_t>(cell.indices[0]));
                               jj.push_back(static_cast<std::int32_t>(cell.indices[1]));
                               rho.push_back(p[0]);
                               prs.push_back((gam - 1.0) * (p[3] - 0.5 * (p[1] * p[1] + p[2] * p[2]) / p[0]));
                               uu.push_back(p[1] / p[0]);
                               vv.push_back(p[2] / p[0]);
                           });
    // All ranks participate in this reduction before any rank returns.
    const std::int32_t mlev = static_cast<std::int32_t>(
        par::max(static_cast<double>(mesh[mesh_id_t::cells].max_level())));

    // Gather and sort by (level, j, i), matching serial leaf order and the
    // SAMLEAF1 layout read by post/leaf_io.py.
#ifdef SAMURAI_WITH_MPI
    if (par::size() > 1)
    {
        std::vector<std::vector<std::int32_t>> g_lev, g_ii, g_jj;
        std::vector<std::vector<double>>       g_rho, g_prs, g_uu, g_vv;
        boost::mpi::gather(par::world(), lev, g_lev, 0);
        boost::mpi::gather(par::world(), ii, g_ii, 0);
        boost::mpi::gather(par::world(), jj, g_jj, 0);
        boost::mpi::gather(par::world(), rho, g_rho, 0);
        boost::mpi::gather(par::world(), prs, g_prs, 0);
        boost::mpi::gather(par::world(), uu, g_uu, 0);
        boost::mpi::gather(par::world(), vv, g_vv, 0);
        const std::size_t n_glob = par::sum_sz(lev.size());
        if (par::rank() != 0)
        {
            return n_glob;
        }
        lev.clear();
        ii.clear();
        jj.clear();
        rho.clear();
        prs.clear();
        uu.clear();
        vv.clear();
        for (std::size_t r = 0; r < g_lev.size(); ++r)
        {
            lev.insert(lev.end(), g_lev[r].begin(), g_lev[r].end());
            ii.insert(ii.end(), g_ii[r].begin(), g_ii[r].end());
            jj.insert(jj.end(), g_jj[r].begin(), g_jj[r].end());
            rho.insert(rho.end(), g_rho[r].begin(), g_rho[r].end());
            prs.insert(prs.end(), g_prs[r].begin(), g_prs[r].end());
            uu.insert(uu.end(), g_uu[r].begin(), g_uu[r].end());
            vv.insert(vv.end(), g_vv[r].begin(), g_vv[r].end());
        }
        std::vector<std::size_t> ord(lev.size());
        for (std::size_t k = 0; k < ord.size(); ++k)
        {
            ord[k] = k;
        }
        std::sort(ord.begin(),
                  ord.end(),
                  [&](std::size_t a, std::size_t b)
                  {
                      if (lev[a] != lev[b]) { return lev[a] < lev[b]; }
                      if (jj[a] != jj[b]) { return jj[a] < jj[b]; }
                      return ii[a] < ii[b];
                  });
        std::vector<std::int32_t> t_lev(ord.size()), t_ii(ord.size()), t_jj(ord.size());
        std::vector<double>       t_rho(ord.size()), t_prs(ord.size());
        std::vector<double>       t_uu(uu.size()), t_vv(vv.size());
        for (std::size_t k = 0; k < ord.size(); ++k)
        {
            t_lev[k] = lev[ord[k]];
            t_ii[k]  = ii[ord[k]];
            t_jj[k]  = jj[ord[k]];
            t_rho[k] = rho[ord[k]];
            t_prs[k] = prs[ord[k]];
            t_uu[k]  = uu[ord[k]];
            t_vv[k]  = vv[ord[k]];
        }
        lev.swap(t_lev);
        ii.swap(t_ii);
        jj.swap(t_jj);
        rho.swap(t_rho);
        prs.swap(t_prs);
        uu.swap(t_uu);
        vv.swap(t_vv);
    }
#endif
    const std::int32_t n = static_cast<std::int32_t>(lev.size());
    std::ofstream      f(path, std::ios::binary);
    if (!f)
    {
        return 0;
    }
    const char         magic[8] = {'S', 'A', 'M', 'L', 'E', 'A', 'F', '1'};
    const std::int32_t version  = 1;
    const std::int32_t pad      = 0;
    f.write(magic, 8);
    f.write(reinterpret_cast<const char*>(&version), 4);
    f.write(reinterpret_cast<const char*>(&n), 4);
    f.write(reinterpret_cast<const char*>(&mlev), 4);
    f.write(reinterpret_cast<const char*>(&pad), 4);
    f.write(reinterpret_cast<const char*>(&Lbox), 8);
    f.write(reinterpret_cast<const char*>(&t), 8);
    f.write(reinterpret_cast<const char*>(lev.data()), 4L * n);
    f.write(reinterpret_cast<const char*>(ii.data()), 4L * n);
    f.write(reinterpret_cast<const char*>(jj.data()), 4L * n);
    f.write(reinterpret_cast<const char*>(rho.data()), 8L * n);
    f.write(reinterpret_cast<const char*>(prs.data()), 8L * n);
    // Velocity goes to the <stem>.uv companion: "SAMLEAFV", int32 n, then u[n],
    // v[n] as doubles, records in the same order as the main dump.
    {
        std::ofstream      g(std::filesystem::path(path).replace_extension(".uv"), std::ios::binary);
        const char         magic_v[8] = {'S', 'A', 'M', 'L', 'E', 'A', 'F', 'V'};
        g.write(magic_v, 8);
        g.write(reinterpret_cast<const char*>(&n), 4);
        g.write(reinterpret_cast<const char*>(uu.data()), 8L * n);
        g.write(reinterpret_cast<const char*>(vv.data()), 8L * n);
    }
    return static_cast<std::size_t>(n);
}

// ---------------------------------------------------------------- run record --
// Ordered "key": value pairs of one JSON object (values rendered with 17
// significant digits).
class JsonFields
{
  public:

    template <class T>
    void num(const std::string& key, const T& v)
    {
        std::ostringstream os;
        os.precision(17);
        os << v;
        m_kv.emplace_back(key, os.str());
    }
    void str(const std::string& key, const std::string& v)
    {
        m_kv.emplace_back(key, "\"" + v + "\"");
    }
    template <class It>
    void array(const std::string& key, It first, It last)
    {
        std::ostringstream os;
        os.precision(17);
        os << "[";
        for (It it = first; it != last; ++it)
        {
            os << (it != first ? ", " : "") << *it;
        }
        os << "]";
        m_kv.emplace_back(key, os.str());
    }
    void raw(const std::string& key, const std::string& text)
    {
        m_kv.emplace_back(key, text);
    }
    void append(const JsonFields& other)
    {
        m_kv.insert(m_kv.end(), other.m_kv.begin(), other.m_kv.end());
    }
    // the fields, one per line, each line starting with `indent`
    std::string render(const std::string& indent) const
    {
        std::string out;
        for (std::size_t k = 0; k < m_kv.size(); ++k)
        {
            out += indent + "\"" + m_kv[k].first + "\": " + m_kv[k].second + (k + 1 < m_kv.size() ? ",\n" : "\n");
        }
        return out;
    }
    // a JSON object {fields} whose closing brace is indented by `indent`
    std::string object(const std::string& indent) const
    {
        return "{\n" + render(indent + "  ") + indent + "}";
    }

  private:

    std::vector<std::pair<std::string, std::string>> m_kv;
};

// Counters of the prediction limiter (always on) + a one-line summary.
JsonFields ppred_fields(std::string& line)
{
    const ppred::State& G  = ppred::g;
    const auto          cr = par::sum(G.calls_refine), cg = par::sum(G.calls_ghost);
    const auto          gr = par::sum(G.groups_refine), gh = par::sum(G.ghosts);
    const auto          rl = par::sum(G.rho_limited), pl = par::sum(G.p_limited);
    const auto          pb = par::sum(G.parent_bad), qb = par::sum(G.post_bad), rm = par::sum(G.replica_mismatch);
    const double        tm = par::min(G.theta_min);
    JsonFields          J;
    J.num("pp_eps_rho", G.eps_rho);
    J.num("pp_eps_p", G.eps_p);
    J.num("pp_theta_calls", cr + cg);
    J.num("pp_theta_calls_refine", cr);
    J.num("pp_theta_calls_ghost", cg);
    J.num("pp_theta_min", tm);
    J.num("pp_groups_refine", gr);
    J.num("pp_ghosts", gh);
    J.num("pp_rho_limited", rl);
    J.num("pp_p_limited", pl);
    J.num("pp_parent_bad", pb);
    J.num("pp_post_bad", qb);
    J.num("pp_replica_mismatch", rm);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "pp-predict: theta_calls=%llu (refine %llu of %llu groups, ghost %llu of %llu) theta_min=%.6g "
                  "rho_limited=%llu p_limited=%llu parent_bad=%llu post_bad=%llu replica_mismatch=%llu",
                  cr + cg, cr, gr, cg, gh, tm, rl, pl, pb, qb, rm);
    line = buf;
    return J;
}

// Counters of Eq. (14) (Löhner in shock flows).
JsonFields linterp_fields(std::string& line)
{
    const linterp::State& G = linterp::g;
    unsigned long long    gr[3];
    for (int s = 0; s < 3; ++s)
    {
        gr[s] = par::sum(G.groups[s]);
    }
    JsonFields J;
    J.num("linear_interpolation", G.on ? 1 : 0);
    J.num("linear_groups_refine", gr[0]);
    J.num("linear_groups_ghost", gr[1]);
    J.num("linear_groups_guard", gr[2]);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "linear interpolation (Löhner): %d, groups refine/ghost/guard=%llu/%llu/%llu",
                  G.on ? 1 : 0, gr[0], gr[1], gr[2]);
    line = buf;
    return J;
}

// Counters of the flux limiter (only when it is on).
JsonFields ppflux_fields(std::string& line)
{
    const ppflux::State& G  = ppflux::g;
    const auto           fc = par::sum(G.faces), ca = par::sum(G.calls), cr = par::sum(G.calls_rho), cp = par::sum(G.calls_p);
    const auto           lu = par::sum(G.lf_unsafe), mi = par::sum(G.missing), ch = par::sum(G.cells_hit);
    const double         tm = par::min(G.theta_min);
    JsonFields           J;
    J.num("pp_flux", 1);
    J.num("ppf_theta_calls", ca);
    J.num("ppf_theta_min", tm);
    J.num("ppf_faces", fc);
    J.num("ppf_calls_rho", cr);
    J.num("ppf_calls_p", cp);
    J.num("ppf_lf_unsafe", lu);
    J.num("ppf_missing", mi);
    J.num("ppf_cells_hit", ch);
    J.array("ppf_alpha", G.alpha, G.alpha + 2);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "pp-flux: theta_calls=%llu of %llu faces (rho %llu, p %llu) theta_min=%.6g lf_unsafe=%llu missing=%llu cells_hit=%llu",
                  ca, fc, cr, cp, tm, lu, mi, ch);
    line = buf;
    return J;
}

// Counters of the transfer guard; calls/acts are collective (equal on all ranks).
JsonFields tguard_fields(std::string& line)
{
    const tguard::State& G  = tguard::g;
    const auto           uw = par::sum(G.unwritten), ui = par::sum(G.unwritten_init);
    const auto           fp = par::sum(G.f_pred), fc = par::sum(G.f_copy), fj = par::sum(G.f_proj), f0 = par::sum(G.f_order0);
    const auto           un = par::sum(G.unfilled);
    JsonFields           J;
    J.num("transfer_calls", G.calls);
    J.num("transfer_acts", G.acts);
    J.num("transfer_unwritten", uw);
    J.num("transfer_unwritten_init", ui);
    J.num("transfer_unwritten_filled", fp + fc + fj + f0);
    J.num("transfer_fill_predict", fp);
    J.num("transfer_fill_copy", fc);
    J.num("transfer_fill_project", fj);
    J.num("transfer_fill_order0", f0);
    J.num("transfer_unfilled", un);
    J.num("transfer_first_step", G.first_step);
    J.num("transfer_last_step", G.last_step);
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "transfer guard: checked %llu transfers, acted %llu; unwritten new leaves %llu (initial build %llu), "
                  "filled %llu (predict %llu copy %llu project %llu order0 %llu), unfilled %llu; first/last step %lld/%lld",
                  G.calls, G.acts, uw, ui, fp + fc + fj + f0, fp, fc, fj, f0, un, G.first_step, G.last_step);
    line = buf;
    return J;
}

// All module counters (collective); the summary lines go to stdout on rank 0
// unless `to` is given.
JsonFields module_fields(std::FILE* to = stdout, const char* prefix = "")
{
    JsonFields J;
    std::string line;
    J.append(ppred_fields(line));
    if (par::rank() == 0)
    {
        std::fprintf(to, "%s%s\n", prefix, line.c_str());
    }
    J.append(linterp_fields(line));
    if (par::rank() == 0)
    {
        std::fprintf(to, "%s%s\n", prefix, line.c_str());
    }
    if (ppflux::g.on)
    {
        J.append(ppflux_fields(line));
        if (par::rank() == 0)
        {
            std::fprintf(to, "%s%s\n", prefix, line.c_str());
        }
    }
    J.append(tguard_fields(line));
    if (par::rank() == 0)
    {
        std::fprintf(to, "%s%s\n", prefix, line.c_str());
    }
    return J;
}

// Results of one run (all counters already reduced over the ranks).
struct RunOut
{
    int                detail_bc_active = 0; // boundary-aware Harten sweep in use (non-periodic MR)
    unsigned long long red_normal = 0, red_tang = 0, red_center = 0, red_rhop = 0; // order-reduce triggers
    long long          ncells = 0;
    double             mu     = -1.0; // dynamic viscosity of the flux (<= 0: inviscid)
    std::size_t        lmin = 0, lmax = 0;
    double             scaling = 0.0, h_fine = 0.0;
    double             l1 = -1.0, l2 = -1.0, linf = -1.0;
    long long          steps   = 0;
    double             t_final = 0.0, dt_first = 0.0, wall = 0.0;
    double             cons_abs[NC]    = {0, 0, 0, 0};
    double             cons_rel[NC]    = {0, 0, 0, 0}; // by the signed initial total
    double             cons_rel_l1[NC] = {0, 0, 0, 0}; // by the L1 norm sum |q| dA at the end
    double             abs_tot[NC]     = {0, 0, 0, 0};
    long long          leaves = 0, leaves_max = 0;
    long long          leaves_rank_max = 0, leaves_rank_min = 0;
    int                ranks = 1;
    std::vector<long long> per_level;
    StageDiag          D;
    double             eps_used = -1.0;
    unsigned long long corner_fixed = 0;
    // coarse/fine faces of one mesh over all ranks, largest over the run; of them
    // the faces whose fine side is on another rank (0 on one rank)
    long long          reflux_faces = 0;
    long long          reflux_cross = 0, reflux_missing = 0;
    long long          reflux_unresolved = 0, reflux_audit_faces = 0;
    int                reflux_bad_lvl = -1;
    long long          reflux_bad_i = 0, reflux_bad_j = 0;
    unsigned long long cell_updates = 0; // leaf updates: the leaf count summed over the time steps
    double             mcups   = 0.0;
    double             rho_min = 0.0, p_min = 0.0;
    LoDiag             LD;
    // boundary-aware Harten sweep: adaptations, sweeps (per run, not per rank)
    // and the census of its boundary-band fill
    unsigned long long dbc_calls = 0, dbc_sweeps = 0;
    BdryFillStats      DBS;
    std::string        dbc_written_ring, dbc_absent_ring, dbc_written_per_level, dbc_absent_per_level;
    JsonFields         modules; // ppred / linterp / ppflux / tguard counters
};

void write_json(const std::string& path, const RunOpts& O, const RunOut& r)
{
    JsonFields T;
    T.str("case", O.case_name);
    T.num("mu", r.mu);
    if (O.kind == CaseKind::ShearWave)
    {
        T.str("regime", O.sw_regime);
    }
    T.num("reynolds", O.reynolds);
    if (O.prandtl > 0.0 && O.prandtl != 1.0)
    {
        T.num("prandtl", O.prandtl);
    }
    if (O.g0_center != "default")
    {
        T.str("g0_center", O.g0_center);
    }
    if (O.vx_box > 0.0)
    {
        T.num("vx_box", O.vx_box);
    }
    if (O.vx_scheme != "smooth")
    {
        T.str("vx_scheme", O.vx_scheme);
    }
    if (O.case_name == "vortex_liu")
    {
        T.num("t_stop", O.t_stop);
        T.num("order", O.order);
        if (O.order == 2)
        {
            T.str("slope_limiter", O.central_slope ? "none" : "vanleer");
        }
    }
    T.num("pred_radius", PRED_RADIUS);
    T.num("nlev", O.nlev);
    T.num("adapt", O.adapt);
    T.num("two_level", O.two_level);
    T.num("eps", O.eps);
    T.num("regularity", MR_REGULARITY);
    T.num("adapt_every", O.adapt_every);
    if (O.lo.on != 0)
    {
        T.num("lohner_adapt", O.lo.on);
        T.num("lohner_eps", O.lo.eps);
        T.num("lohner_refine", O.lo.rref);
        T.num("lohner_coarsen", O.lo.rcrs);
        T.str("lohner_vars", O.lo.vars);
        T.array("lohner_weights", O.lo.wts.begin(), O.lo.wts.end());
        if (O.lo.combine == 1)
        {
            T.str("lohner_combine", "max");
        }
        T.num("buffer_cells", O.amr_buffer);
    }
    T.str("tag", O.tag);

    JsonFields R;
    R.num("ncells", r.ncells);
    R.num("min_level", r.lmin);
    R.num("max_level", r.lmax);
    R.num("scaling_factor", r.scaling);
    R.num("h_fine", r.h_fine);
    R.num("l1", r.l1);
    R.num("l2", r.l2);
    R.num("linf", r.linf);
    R.num("steps", r.steps);
    R.num("t_final", r.t_final);
    R.num("dt_first", r.dt_first);
    R.num("wall_s", r.wall);
    R.num("mcups", r.mcups);
    R.num("cell_updates", r.cell_updates);
    R.num("leaves_time_avg", r.steps > 0 ? static_cast<double>(r.cell_updates) / static_cast<double>(r.steps) : 0.0);
    R.num("n_leaves", r.leaves);
    R.num("n_leaves_finest", r.leaves_max);
    R.num("eps_used", r.eps_used);
    R.num("rho_min", r.rho_min);
    R.num("p_min", r.p_min);
    R.array("leaves_per_level", r.per_level.begin(), r.per_level.end());
    R.array("cons_abs", r.cons_abs, r.cons_abs + NC);
    R.array("cons_rel", r.cons_rel, r.cons_rel + NC);
    R.array("abs_total", r.abs_tot, r.abs_tot + NC);
    if (O.kind == CaseKind::Dmr)
    {
        R.num("recon_reduce_normal", r.red_normal);
        R.num("recon_reduce_tangential", r.red_tang);
        R.num("recon_reduce_center", r.red_center);
    }
    R.num("recon_reduce_rhop", r.red_rhop);
    R.num("foot_x_short", r.D.foot_x_short);
    R.num("foot_x_missing", r.D.foot_x_missing);
    R.num("foot_y_short", r.D.foot_y_short);
    R.num("foot_y_missing", r.D.foot_y_missing);
    R.num("corner_ghosts_written", r.corner_fixed);
    R.num("detail_bc_active", r.detail_bc_active);
    R.num("detail_bc_calls", r.dbc_calls);
    R.num("detail_bc_sweeps", r.dbc_sweeps);
    R.num("detail_bc_ghosts_written", r.DBS.written);
    R.num("detail_bc_ghosts_absent", r.DBS.absent);
    R.num("detail_bc_extrap_dev_max", r.DBS.dev_max);
    R.num("detail_bc_src_absent", r.DBS.src_absent);
    R.num("detail_bc_written_side", r.DBS.written_side);
    R.num("detail_bc_written_corner", r.DBS.written_corner);
    R.num("detail_bc_absent_side", r.DBS.absent_side);
    R.num("detail_bc_absent_corner", r.DBS.absent_corner);
    R.str("detail_bc_written_ring", r.dbc_written_ring);
    R.str("detail_bc_absent_ring", r.dbc_absent_ring);
    R.str("detail_bc_written_per_level", r.dbc_written_per_level);
    R.str("detail_bc_absent_per_level", r.dbc_absent_per_level);
    R.num("detail_bc_dev_level", r.DBS.dev_level);
    R.num("detail_bc_dev_i", r.DBS.dev_i);
    R.num("detail_bc_dev_j", r.DBS.dev_j);
    R.num("detail_bc_dev_ring", r.DBS.dev_ring);
    R.num("detail_bc_dev_is_corner", r.DBS.dev_corner);
    R.num("ranks", r.ranks);
    R.num("leaves_rank_max", r.leaves_rank_max);
    R.num("leaves_rank_min", r.leaves_rank_min);
    R.num("reflux_faces", r.reflux_faces);
    R.num("reflux_cross_rank", r.reflux_cross);
    R.num("reflux_missing", r.reflux_missing);
    R.num("reflux_unresolved", r.reflux_unresolved);
    R.num("reflux_audit_faces", r.reflux_audit_faces);
    R.num("reflux_bad_level", r.reflux_bad_lvl);
    R.num("reflux_bad_i", r.reflux_bad_i);
    R.num("reflux_bad_j", r.reflux_bad_j);
    if (O.reflux_mode != 0)
    {
        R.num("reflux_mode", O.reflux_mode);
        R.num("reflux_fstar_skipped", r.D.reflux_fstar_skipped);
        R.num("reflux_fstar_jump", r.D.reflux_fstar_jump);
    }
    R.array("cons_rel_l1", r.cons_rel_l1, r.cons_rel_l1 + NC);
    R.num("reflux_applied", r.D.reflux_applied);
    R.num("reflux_max_jump", r.D.reflux_max_jump);
    R.append(r.modules);
    if (O.lo.on != 0)
    {
        R.num("lohner_calls", r.LD.calls);
        R.num("lohner_refine_tagged", r.LD.refine_tagged);
        R.num("lohner_feature_tagged", r.LD.refine_tagged - r.LD.buffer_tagged);
        R.num("lohner_buffer_tagged", r.LD.buffer_tagged);
        R.num("lohner_coarsen_tagged", r.LD.coarsen_tagged);
        R.num("lohner_parents_refined", r.LD.parents_refined);
        R.num("lohner_families_merged", r.LD.families_merged);
        R.num("lohner_band_leaves", r.LD.band_leaves);
        R.num("lohner_lo_missing", r.LD.lo_missing);
        R.num("lohner_sib_absent", r.LD.sib_absent);
        R.num("lohner_chi_max_last", r.LD.chi_max);
        R.num("lohner_parent_eval", r.LD.par_eval);
        R.num("lohner_parent_missing", r.LD.par_missing);
        R.num("lohner_parent_feature", r.LD.par_feature);
        R.num("lohner_parent_blocked", r.LD.par_blocked);
        R.num("lohner_jump_blocked", r.LD.jump_blocked);
        R.num("lohner_above_lmin", r.LD.above_lmin);
        R.num("lohner_bdry_written", r.LD.bdry_written);
        R.num("lohner_bdry_src_absent", r.LD.bdry_src_absent);
    }

    T.raw("runs", "[\n    " + R.object("    ") + "\n  ]");
    std::ofstream os(path);
    os << T.object("") << "\n";
}
// ------------------------------------------------- end-of-run diagnostics --
// The census of the boundary-band fill before the Harten detail. written,
// absent and their splits are already counts over the whole run, each band
// position once per fill (boundary.hpp); only src_absent (per rank, must be 0)
// is summed here. The location of dev_max is kept only on the rank that holds
// the maximum.
void reduce_boundary_census(BdryFillStats& DBS, RunOut& R)
{
    DBS.src_absent = par::sum(DBS.src_absent);
    const double dev_local = DBS.dev_max;
    DBS.dev_max            = par::max(DBS.dev_max);
    if (par::size() > 1 && dev_local != DBS.dev_max)
    {
        DBS.dev_level  = -1;
        DBS.dev_i      = 0;
        DBS.dev_j      = 0;
        DBS.dev_ring   = 0;
        DBS.dev_corner = 0;
    }
    R.DBS = DBS;
    std::ostringstream wr, ab, wl, al;
    wr << "[";
    ab << "[";
    for (std::size_t r = 1; r <= 4; ++r)
    {
        if (r > 1)
        {
            wr << ",";
            ab << ",";
        }
        wr << DBS.written_ring[r];
        ab << DBS.absent_ring[r];
    }
    wr << "]";
    ab << "]";
    wl << "[";
    al << "[";
    bool first = true;
    for (std::size_t l = 0; l < 32; ++l)
    {
        if (DBS.written_lvl[l] == 0 && DBS.absent_lvl[l] == 0)
        {
            continue;
        }
        if (!first)
        {
            wl << ",";
            al << ",";
        }
        first = false;
        wl << "[" << l << "," << DBS.written_lvl[l] << "]";
        al << "[" << l << "," << DBS.absent_lvl[l] << "]";
    }
    wl << "]";
    al << "]";
    R.dbc_written_ring      = wr.str();
    R.dbc_absent_ring       = ab.str();
    R.dbc_written_per_level = wl.str();
    R.dbc_absent_per_level  = al.str();
}

// Density errors against the exact solution: the accuracy case (sine wave
// after one period) and the inviscid vortex. Uniform accuracy runs use the
// dense i-major summation order of the uniform reference solver; adapted and
// two-level meshes use sum |d| dA / A (equal on a uniform mesh).
template <class Field>
void error_norms(const Field& q, const RunOpts& O, const Config& c, double t, RunOut& R)
{
    const auto&  mesh  = q.mesh();
    const double gamma = c.gas.gamma;
    if (O.kind == CaseKind::Accuracy && R.lmin == R.lmax)
    {
        const long long     N = O.ncells;
        std::vector<double> err(static_cast<std::size_t>(N * N), 0.0);
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const long long i  = static_cast<long long>(cell.indices[0]);
                                   const long long j  = static_cast<long long>(cell.indices[1]);
                                   const double    dc = mesh.cell_length(cell.level);
                                   const double    ex = sinwave_cell_average(i, j, dc, dc);
                                   const double*   W  = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   err[static_cast<std::size_t>(i * N + j)] = W[0] - ex;
                               });
        double e1 = 0, e2 = 0, e3 = 0;
        for (long long i = 0; i < N; ++i)
        {
            for (long long j = 0; j < N; ++j)
            {
                const double d = err[static_cast<std::size_t>(i * N + j)];
                e1 += std::fabs(d);
                e2 += d * d;
                e3 = (e3 > std::fabs(d)) ? e3 : std::fabs(d);
            }
        }
        // every rank walks the whole dense array, only its own cells are non-zero
        e1 = par::sum(e1);
        e2 = par::sum(e2);
        e3 = par::max(e3);
        e1 /= static_cast<double>(N * N);
        e2     = std::sqrt(e2 / static_cast<double>(N * N));
        R.l1   = e1;
        R.l2   = e2;
        R.linf = e3;
        return;
    }
    if (O.kind != CaseKind::Accuracy && O.kind != CaseKind::Vortex)
    {
        return;
    }
    double       e1 = 0, e2 = 0, e3 = 0;
    const double A  = (c.xmax - c.xmin) * (c.ymax - c.ymin);
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               const double dc = mesh.cell_length(cell.level);
                               double       ex;
                               if (O.kind == CaseKind::Accuracy)
                               {
                                   ex = sinwave_cell_average(static_cast<long long>(cell.indices[0]), static_cast<long long>(cell.indices[1]), dc, dc);
                               }
                               else
                               {
                                   double exv[4];
                                   vortex_cell_average(cell.center(0), cell.center(1), dc, t, gamma, exv);
                                   ex = exv[0];
                               }
                               const double* W = q.data() + static_cast<std::size_t>(cell.index) * NC;
                               const double  d = W[0] - ex;
                               e1 += std::fabs(d) * dc * dc;
                               e2 += d * d * dc * dc;
                               e3 = (e3 > std::fabs(d)) ? e3 : std::fabs(d);
                           });
    R.l1   = par::sum(e1) / A;
    R.l2   = std::sqrt(par::sum(e2) / A);
    R.linf = par::max(e3);
}

// A stage produced a non-positive state: report where (stderr), write the
// counters (<tag>.json with "blowup": 1) and the leaves (<tag>.bin.blowup),
// stop with exit code 2. Collective; every rank enters.
template <class Field>
[[noreturn]] void report_blowup(const Field& q, const std::vector<double>& prim, bool local_ok, const RunOpts& O, long long nstep,
                                int stage, double t, double dt, double scaling, double gamma)
{
    const auto& mesh = q.mesh();
    if (par::size() > 1)
    {
        std::fprintf(stderr, "rank %d: %s\n", par::rank(), local_ok ? "state ok here" : "NON-POSITIVE STATE HERE");
    }
    std::fprintf(stderr, "the program blows up! step=%lld stage=%d t=%.17g dt=%.17g leaves=%zu\n",
                 nstep, stage, t, dt, mesh.nb_cells(samurai::MRMeshId::cells));
    std::vector<long long> census(mesh.max_level() + 2, 0);
    double                 worst_rho = 1e300, worst_p = 1e300;
    double                 wx = 0.0, wy = 0.0;
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               census[cell.level]++;
                               const double* P = &prim[static_cast<std::size_t>(cell.index) * NC];
                               if (P[0] < worst_rho)
                               {
                                   worst_rho = P[0];
                                   wx        = cell.center(0);
                                   wy        = cell.center(1);
                               }
                               worst_p = std::min(worst_p, P[3]);
                           });
    for (std::size_t l = mesh.min_level(); l <= mesh.max_level(); ++l)
    {
        std::fprintf(stderr, "   level %zu: %lld leaves\n", l, census[l]);
    }
    std::fprintf(stderr, "   min rho = %.6g at (%.6g, %.6g), min p = %.6g\n", worst_rho, wx, wy, worst_p);
    // the line above cannot see a NaN, so name the first failing leaf
    // (iteration order), the non-finite count and where min p sits
    long long   nbad = 0, nnf = 0;
    bool        have = false;
    std::size_t blv  = 0;
    long long   bi = 0, bj = 0;
    double      bx = 0.0, by = 0.0, brho = 0.0, bp = 0.0, pmn = 1e300, pmx = 0.0, pmy = 0.0;
    int         bnf = 0;
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               const std::size_t fl = static_cast<std::size_t>(cell.index);
                               const double*     P  = &prim[fl * NC];
                               const double*     W  = q.data() + fl * NC;
                               const bool nonfin = !(std::isfinite(W[0]) && std::isfinite(W[1]) && std::isfinite(W[2]) && std::isfinite(W[3])
                                                     && std::isfinite(P[3]));
                               if (P[3] < pmn)
                               {
                                   pmn = P[3];
                                   pmx = cell.center(0);
                                   pmy = cell.center(1);
                               }
                               if (nonfin || P[0] < 0 || P[3] < 0)
                               {
                                   ++nbad;
                                   nnf += nonfin ? 1 : 0;
                                   if (!have)
                                   {
                                       have = true;
                                       blv  = cell.level;
                                       bi   = static_cast<long long>(cell.indices[0]);
                                       bj   = static_cast<long long>(cell.indices[1]);
                                       bx   = cell.center(0);
                                       by   = cell.center(1);
                                       brho = P[0];
                                       bp   = P[3];
                                       bnf  = nonfin ? 1 : 0;
                                   }
                               }
                           });
    std::fprintf(stderr, "   min p = %.6g at (%.6g, %.6g); failing leaves = %lld (non-finite %lld)\n", pmn, pmx, pmy, nbad, nnf);
    if (have)
    {
        std::fprintf(stderr, "   first failing leaf: level %zu (i,j)=(%lld,%lld) at (%.9g, %.9g) rho=%.9g p=%.9g non-finite=%d\n", blv,
                     bi, bj, bx, by, brho, bp, bnf);
    }
    const JsonFields modules = module_fields(stderr, "   ");
    if (par::rank() == 0)
    {
        JsonFields run;
        run.num("ncells", O.ncells);
        run.num("steps", nstep);
        run.num("t_final", t);
        run.append(modules);
        run.num("n_leaves", mesh.nb_cells(samurai::MRMeshId::cells));
        JsonFields top;
        top.str("case", O.case_name);
        top.str("tag", O.tag);
        top.num("blowup", 1);
        top.raw("runs", "[" + run.object("  ") + "]");
        std::ofstream os(std::filesystem::path(O.dump).replace_extension(".json"));
        os << top.object("") << "\n";
    }
    dump_leaves(q, scaling, gamma, t, O.dump + ".blowup");
    std::fprintf(stderr, "   wrote %s.blowup\n", O.dump.c_str());
    std::exit(2);
}

// The stdout summary of one run (rank 0).
void print_summary(const RunOpts& O, const RunOut& r)
{
    if (O.kind == CaseKind::Accuracy || O.kind == CaseKind::Vortex)
    {
        std::printf("%6s %24s %24s %24s %8s\n", "N", "L1", "L2", "Linf", "steps");
        std::printf("%6lld %24.16e %24.16e %24.16e %8lld\n", r.ncells, r.l1, r.l2, r.linf, r.steps);
    }
    else
    {
        std::printf("%6lld  steps = %lld   t = %.17g\n", r.ncells, r.steps, r.t_final);
    }
    std::printf("   levels=[%zu,%zu] scaling=%.17g h_fine=%.17g leaves=%lld (finest %lld) wall=%.3f s  Mcups=%.3f\n", r.lmin, r.lmax,
                r.scaling, r.h_fine, r.leaves, r.leaves_max, r.wall, r.mcups);
    std::printf("   conservation |d(sum q dA) - boundary flux|: %.3e %.3e %.3e %.3e\n", r.cons_abs[0], r.cons_abs[1], r.cons_abs[2], r.cons_abs[3]);
    std::printf("   conservation relative: %.3e %.3e %.3e %.3e   |q| totals: %.4g %.4g %.4g %.4g\n", r.cons_rel[0], r.cons_rel[1],
                r.cons_rel[2], r.cons_rel[3], r.abs_tot[0], r.abs_tot[1], r.abs_tot[2], r.abs_tot[3]);
    if (O.kind == CaseKind::Dmr)
    {
        std::printf("   order-reduce fallback triggers: normal=%llu tangential=%llu center=%llu\n", r.red_normal, r.red_tang, r.red_center);
    }
    std::printf("   order-reduce on non-positive density or internal energy: extra triggers=%llu\n", r.red_rhop);
    std::printf("   footprint: x_short=%llu x_missing=%llu y_short=%llu y_missing=%llu   corner_ghosts=%llu\n", r.D.foot_x_short,
                r.D.foot_x_missing, r.D.foot_y_short, r.D.foot_y_missing, r.corner_fixed);
    std::printf("   reflux faces=%lld applied=%llu max|dF_rho|=%.3e   rho_min=%.6g p_min=%.6g\n", r.reflux_faces, r.D.reflux_applied,
                r.D.reflux_max_jump, r.rho_min, r.p_min);
    if (par::size() > 1 || r.reflux_unresolved != 0)
    {
        std::printf("   face audit: unresolved=%lld of %lld   cross_rank=%lld missing=%lld\n", r.reflux_unresolved, r.reflux_audit_faces,
                    r.reflux_cross, r.reflux_missing);
    }
    if (O.lo.on)
    {
        std::printf("   Loehner indicator (MPI-AMRVAC refine_criterion 3, eps=%g r_ref=%g r_crs=%g vars=%s buffer=%d): passes=%llu "
                    "last chi_max=%.6g\n",
                    O.lo.eps, O.lo.rref, O.lo.rcrs, O.lo.vars.c_str(), O.amr_buffer, r.LD.calls, r.LD.chi_max);
        std::printf("   Loehner tags before graduation: refine=%llu (feature %llu, band %llu) coarsen=%llu band_leaves=%llu; "
                    "after graduation: parents refined=%llu families merged=%llu\n",
                    r.LD.refine_tagged, r.LD.refine_tagged - r.LD.buffer_tagged, r.LD.buffer_tagged, r.LD.coarsen_tagged,
                    r.LD.band_leaves, r.LD.parents_refined, r.LD.families_merged);
        std::printf("   Loehner parent level: eval=%llu missing=%llu feature=%llu blocked=%llu\n", r.LD.par_eval, r.LD.par_missing,
                    r.LD.par_feature, r.LD.par_blocked);
        std::printf("   Loehner gates: lo_missing=%llu sib_absent=%llu bdry_src_absent=%llu (bdry_written=%llu); jump_blocked=%llu "
                    "above_lmin=%llu\n",
                    r.LD.lo_missing, r.LD.sib_absent, r.LD.bdry_src_absent, r.LD.bdry_written, r.LD.jump_blocked, r.LD.above_lmin);
    }
    std::fflush(stdout);
}
} // namespace
