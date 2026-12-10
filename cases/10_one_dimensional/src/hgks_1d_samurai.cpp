// hgks_1d_samurai.cpp -- one-dimensional HGKS on a samurai mesh.
//
// Milestone M3/M4 of docs/PORT_HGKS_samurai_2026-09-18.md: the same scheme as
// hgks_1d_uniform.cpp (WENO5-AO(5,3) on characteristic variables with WENO-Z
// weights + the GKS interface flux of gks_kernels.hpp + two-stage fourth-order
// S2O4 time marching), but with the mesh, the ghost cells and the boundary
// conditions provided by samurai.
//
// M3 (2026-09-19) was the UNIFORM arm (min_level == max_level).
// M4 (2026-09-19, this round) adds the STATIC TWO-LEVEL grid of
// docs/PREREG_gks_vs_solform_crosslevel_2026-09-19.md sec.1: cells with
// x < x_split sit on level L, cells with x >= x_split on level L+1, the mesh is
// built once and never touched again (the multiresolution adaptation is still
// never called).  The single level jump already satisfies samurai's graduation
// rule, and make_graduation() is run anyway so that the rule -- not our
// arithmetic -- fixes the transition.
//
// Coarse/fine faces.  samurai evaluates fluxes level by level, so the face
// shared by a coarse leaf and its finer neighbour is computed TWICE, once from
// predicted ghosts on the coarse side and once from projected ghosts on the
// fine side, and the two values differ (~/samurai_eval/CLAUDE.md pitfall 17).
// The rule of the frozen code (reconstruction_path = unique_face), reproduced
// in reactive_euler_1d.cpp, is applied here as well: BOTH sides use the value
// computed on the FINE side.  It is implemented as an overwrite of the stored
// per-cell face flux (not as an rhs correction), so the two copies of a shared
// face are literally the same double and the telescoping sum stays exact.
//
// The reconstruction and the characteristic projection are NOT copied here:
// both drivers include hgks_recon.hpp, so "same numbers to 1e-12" (criterion
// M3-a) is a statement about the mesh/ghost/assembly layer only.
//
// Algorithms and provenance: see hgks_recon.hpp and gks_kernels.hpp
// (K. Xu, JCP 171 (2001) 289-335; X. Ji, F. Zhao, W. Shyy, K. Xu, JCP 356
// (2018) 150-173; X. Ji, K. Xu, CiCP 28(2) (2020) 539-590).
//
// Usage
//   hgks_1d_samurai --case accuracy --level 7 [--metrics-file m.json]
//   hgks_1d_samurai --case sod      --level 7 --out-csv sod_L7.csv
//   hgks_1d_samurai --case lax      --level 7 --flux-dump flux_L7.csv
//   hgks_1d_samurai --case accuracy --level 5 --two-level 1   (levels 5 and 6)
//
// samurai pitfalls obeyed (see ~/samurai_eval/CLAUDE.md):
//   11  no CLI option name that samurai::initialize() already registered
//   12  get_interval() only matches the interval start -> the footprint of
//       every leaf interval is checked explicitly and counted
//   15  max_stencil_radius(3) == 3 ghost layers, which polynomial
//       extrapolation supports natively (radius 4 needed the library patch)
//   16  every field whose ghosts are read carries its own boundary condition
//   18  the physical box fixes the cell count: box [0,L] gives 2^level cells

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <samurai/algorithm.hpp>
#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/algorithm/update_fields.hpp>
#include <samurai/bc.hpp>
#include <samurai/cell_flag.hpp>
#include <samurai/field.hpp>
#include <samurai/mesh_config.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/mr/operators.hpp>
#include <samurai/samurai.hpp>
#include <samurai/subset/node.hpp>

#include "gks_kernels.hpp"
#include "hgks_recon.hpp"

// Prediction radius of the MESH operator (the cross-level ghosts).  Radius 1 is
// the 3-point (third-order) prediction of stock samurai; radius 2 is the 5-point
// (fifth-order) one, which needs the install_p5 prefix
// (samurai_update_outer_ghost_radius2.patch, CODE_ATLAS 5.4).  The 1-D
// production caliber of this project is radius 2 (CODE_ATLAS 5.8), so the
// cross-level judgement is made there; radius 1 is recorded alongside.
#ifndef PRED_RADIUS
#define PRED_RADIUS 1
#endif

namespace
{
constexpr std::size_t dim = 1;
constexpr std::size_t NC  = 3; // rho, rho u, E

constexpr double kPi = 3.14159265358979323846;

// footprint of one face: cells (face-3 ... face+2); reconstructing the two
// cells that own the face needs one more cell on each side than WENO5 itself.
constexpr int RL = 3;
constexpr int RR = 3;

// ---------------------------------------------------------------------------
// Zeroth-order extrapolation ("free" / transmissive) boundary condition: the
// boundary cell is repeated into every ghost layer.  Same rule as
// hgks_1d_uniform.cpp::apply_bc() in the Bc::Free branch; the implementation
// pattern is reactive_euler_1d.cpp::OutflowImpl.
// ---------------------------------------------------------------------------
template <std::size_t StencilSize, class Field>
struct OutflowImpl : public samurai::Bc<Field>
{
    INIT_BC(OutflowImpl, StencilSize)

    apply_function_t get_apply_function(constant_stencil_size_t, const direction_t&) const override
    {
        return [](Field& u, const stencil_cells_t& cells, const value_t&)
        {
            constexpr std::size_t ghost0 = StencilSize / 2;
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

// ---------------------------------------------------------------------------
struct CaseDef
{
    std::string name;
    double xmin = 0.0, xmax = 1.0;
    double t_end = 0.2;
    bool periodic = false;
    double cfl = 0.5;
    double K_dof = 4.0, c1 = 0.0, c2 = 0.0;
    // Riemann data (unused by the sine-wave case)
    double PL[3] = {0, 0, 0}, PR[3] = {0, 0, 0};
};

CaseDef make_case(const std::string& name)
{
    CaseDef c;
    c.name = name;
    if (name == "accuracy")
    {
        // sine density wave, domain [0,2], periodic, t = 2 (one period),
        // inviscid and no artificial collision time: identical to
        // hgks_1d_uniform.cpp::run_sinwave.
        c.xmin = 0.0; c.xmax = 2.0; c.t_end = 2.0; c.periodic = true;
        c.cfl = 0.5; c.K_dof = 4.0; c.c1 = 0.0; c.c2 = 0.0;
    }
    else if (name == "sod" || name == "lax")
    {
        c.xmin = 0.0; c.xmax = 1.0; c.periodic = false;
        c.cfl = 0.5; c.K_dof = 4.0; c.c1 = 0.05; c.c2 = 1.0;
        if (name == "lax")
        {
            c.PL[0] = 0.445; c.PL[1] = 0.698; c.PL[2] = 3.528;
            c.PR[0] = 0.5;   c.PR[1] = 0.0;   c.PR[2] = 0.571;
            c.t_end = 0.16;
        }
        else
        {
            c.PL[0] = 1.0;   c.PL[1] = 0.0;   c.PL[2] = 1.0;
            c.PR[0] = 0.125; c.PR[1] = 0.0;   c.PR[2] = 0.1;
            c.t_end = 0.2;
        }
    }
    else
    {
        throw std::runtime_error("unknown --case " + name);
    }
    return c;
}

// exact cell average of rho = 1 + 0.2 sin(pi x) over cell j of a mesh whose
// left end is x = 0.  Index form and arithmetic grouping as in
// hgks_1d_uniform.cpp::sinwave_cell_average (which follows the reference's
// accuracy_test.cpp), so the two initial conditions agree bitwise.
double sinwave_cell_average(long long j, double dx)
{
    return 1.0 - 0.2 / kPi / dx * (std::cos(kPi * (j + 1) * dx) - std::cos(kPi * j * dx));
}

struct StencilReport
{
    long long intervals = 0, short_left = 0, short_right = 0;
    int worst_missing = 0;
};

// ---------------------------------------------------------------------------
// One S2O4 stage: reconstruct every leaf cell, evaluate the GKS flux on every
// face, then update the leaves from the step's initial state.
//
// Flux bookkeeping.  The GKS flux is already integrated over the step:
// f = dt f(0) and f_t = dt^2 df/dt(0), and the update does NOT multiply by dt
// again (CODE_ATLAS 5.10).  S2O4 needs both stages' (f, f_t) on each face, so
// they are stored per leaf cell, once for the cell's left face and once for its
// right face.  The two copies of a shared face come from the same evaluation,
// i.e. they are the same double, which is what makes the telescoping sum -- and
// hence conservation -- exact to summation round-off (criterion M3-b).
//
// On a coarse/fine interface that is no longer automatic: the shared face is
// evaluated once per level and the two values differ.  Pass B below overwrites
// the COARSE cell's stored copy with the FINE one, which restores both the
// unique-face rule of the frozen code and the exact telescoping.
// ---------------------------------------------------------------------------
struct Stage
{
    // [stage][cell*NC + comp]
    std::array<std::vector<double>, 2> fL, ftL, fR, ftR;
};

// One end face of a same-level leaf interval.  Only those can sit on a level
// jump, so recording them is enough (reactive_euler_1d.cpp, same structure).
struct EndFace
{
    std::size_t level;
    long long idx;          // face index on its own level
    std::size_t cell_flat;  // flat index of the leaf that owns the face
    int side;               // 0 = left face of that leaf, 1 = right face
    double f[NC], ft[NC];
};

struct CrossLevelReport
{
    long long end_faces = 0;
    long long fixed = 0;     // coarse faces overwritten with the fine value
    double max_jump = 0.0;   // largest |F_fine - F_coarse| seen (density flux)
};

template <class Field>
void one_stage(Field& q, const std::vector<double>& q_old, Stage& S, int stage, double dt,
               const gks::GasModel& gas, double gamma, const gks::S2O4Coef& sc,
               StencilReport& rep, CrossLevelReport& xrep, bool periodic,
               double* bflux_left, double* bflux_right,
               std::vector<double>* dump_f, std::vector<double>* dump_ft, long long nfaces_glob)
{
    using mesh_t     = typename Field::mesh_t;
    using mesh_id_t  = typename mesh_t::mesh_id_t;
    using interval_t = typename mesh_t::interval_t;

    const auto& mesh = q.mesh();
    double* qd       = q.data();
    const double* ud = q.data();

    // admissibility of a reconstructed face state, as in hgks_1d_uniform.cpp
    auto admissible = [&](const double* Wf)
    {
        if (!(Wf[0] > 0.0)) return false;
        const double lam = (gas.K_dof + 1.0) * 0.25 * (Wf[0] / (Wf[2] - 0.5 * Wf[1] * Wf[1] / Wf[0]));
        return (lam > 0.0) && (lam == lam);
    };

    std::vector<double> Lv, Ld, Rv, Rd; // per reconstructed cell, NC each
    std::vector<double> fbuf, ftbuf;    // per face, NC each
    std::vector<EndFace> ends;

    // ---- pass A: reconstruct, evaluate every face, store the fluxes --------
    samurai::for_each_interval(
        mesh[mesh_id_t::cells],
        [&](std::size_t level, const auto& i, const auto&)
        {
            const auto n    = static_cast<std::size_t>(i.size());
            const double dx = mesh.cell_length(level);
            const double h  = dx;

            const interval_t foot{i.start - RL, i.end + RR};
            const auto& ri = mesh.get_interval(level, foot);
            rep.intervals++;
            if (ri.start > foot.start)
            {
                rep.short_left++;
                rep.worst_missing = std::max(rep.worst_missing, static_cast<int>(ri.start - foot.start));
            }
            if (ri.end < foot.end)
            {
                rep.short_right++;
                rep.worst_missing = std::max(rep.worst_missing, static_cast<int>(foot.end - ri.end));
            }
            const long long base = static_cast<long long>(ri.index);

            Lv.resize((n + 2) * NC); Ld.resize((n + 2) * NC);
            Rv.resize((n + 2) * NC); Rd.resize((n + 2) * NC);
            fbuf.resize((n + 1) * NC); ftbuf.resize((n + 1) * NC);

            // ---- reconstruction, cell by cell (cells i.start-1 ... i.end) ----
            for (std::size_t m = 0; m < n + 2; ++m)
            {
                const long long cidx = static_cast<long long>(i.start) - 1 + static_cast<long long>(m);
                const double* w0p = ud + static_cast<std::size_t>(base + cidx) * NC;
                const double* wmp = ud + static_cast<std::size_t>(base + cidx - 1) * NC;
                const double* wpp = ud + static_cast<std::size_t>(base + cidx + 1) * NC;

                double base_l[3], base_r[3];
                double Pm[3], P0[3], Pp[3];
                hgksr::con_to_prim(wmp, gamma, Pm);
                hgksr::con_to_prim(w0p, gamma, P0);
                hgksr::con_to_prim(wpp, gamma, Pp);
                for (int j = 0; j < 3; ++j)
                {
                    base_l[j] = 0.5 * (Pm[j] + P0[j]);
                    base_r[j] = 0.5 * (Pp[j] + P0[j]);
                }

                double stencil[5][3];
                for (int s = 0; s < 5; ++s)
                {
                    const double* ws = ud + static_cast<std::size_t>(base + cidx - 2 + s) * NC;
                    for (int j = 0; j < 3; ++j) stencil[s][j] = ws[j];
                }

                double* Lvm = &Lv[m * NC]; double* Ldm = &Ld[m * NC];
                double* Rvm = &Rv[m * NC]; double* Rdm = &Rd[m * NC];

                // --- left face of the cell (right state of the face on its left)
                {
                    double C[5][3];
                    for (int s = 0; s < 5; ++s) hgksr::to_characteristic(base_l, gamma, stencil[s], C[s]);
                    double var[3], der[3];
                    for (int j = 0; j < 3; ++j)
                        hgksr::ao_left(C[0][j], C[1][j], C[2][j], C[3][j], C[4][j], h, var[j], der[j]);
                    hgksr::from_characteristic(base_l, gamma, var, Lvm);
                    hgksr::from_characteristic(base_l, gamma, der, Ldm);
                }
                // --- right face of the cell (left state of the face on its right)
                {
                    double C[5][3];
                    for (int s = 0; s < 5; ++s) hgksr::to_characteristic(base_r, gamma, stencil[s], C[s]);
                    double var[3], der[3];
                    for (int j = 0; j < 3; ++j)
                        hgksr::ao_right(C[0][j], C[1][j], C[2][j], C[3][j], C[4][j], h, var[j], der[j]);
                    hgksr::from_characteristic(base_r, gamma, var, Rvm);
                    hgksr::from_characteristic(base_r, gamma, der, Rdm);
                }

                // safety net: one inadmissible face state drops the whole cell's
                // reconstruction to first order (cell average, zero slope)
                if (!admissible(Lvm) || !admissible(Rvm))
                {
                    for (int j = 0; j < 3; ++j)
                    {
                        Lvm[j] = w0p[j]; Rvm[j] = w0p[j];
                        Ldm[j] = 0.0;    Rdm[j] = 0.0;
                    }
                }
            }

            // ---- fluxes, face by face (faces i.start ... i.end) ----
            for (std::size_t kk = 0; kk <= n; ++kk)
            {
                gks::FaceState fs;
                for (int j = 0; j < 3; ++j)
                {
                    fs.wl[j]  = Rv[kk * NC + j];       fs.dwl[j] = Rd[kk * NC + j];
                    fs.wr[j]  = Lv[(kk + 1) * NC + j]; fs.dwr[j] = Ld[(kk + 1) * NC + j];
                }
                gks::collision_center(fs.wl, fs.dwl, fs.wr, fs.dwr, gas, fs.w0, fs.dw0);
                const gks::FaceFlux ff = gks::face_flux(fs, dt, gas);
                for (int j = 0; j < 3; ++j)
                {
                    fbuf[kk * NC + j]  = ff.f[j];
                    ftbuf[kk * NC + j] = ff.f_t[j];
                }

                const long long fidx = static_cast<long long>(i.start) + static_cast<long long>(kk);
                if (dump_f && fidx >= 0 && fidx <= nfaces_glob)
                {
                    for (int j = 0; j < 3; ++j)
                    {
                        (*dump_f)[static_cast<std::size_t>(fidx) * NC + j]  = ff.f[j];
                        (*dump_ft)[static_cast<std::size_t>(fidx) * NC + j] = ff.f_t[j];
                    }
                }
            }

            // ---- store the two faces of every leaf cell ------------------
            for (std::size_t kk = 0; kk < n; ++kk)
            {
                const std::size_t fl = static_cast<std::size_t>(base + static_cast<long long>(i.start) + static_cast<long long>(kk));
                for (int j = 0; j < 3; ++j)
                {
                    S.fL[stage][fl * NC + j]  = fbuf[kk * NC + j];
                    S.ftL[stage][fl * NC + j] = ftbuf[kk * NC + j];
                    S.fR[stage][fl * NC + j]  = fbuf[(kk + 1) * NC + j];
                    S.ftR[stage][fl * NC + j] = ftbuf[(kk + 1) * NC + j];
                }
            }

            // ---- the two end faces, candidates for a level jump -----------
            {
                EndFace el;
                el.level = level; el.idx = static_cast<long long>(i.start); el.side = 0;
                el.cell_flat = static_cast<std::size_t>(base + static_cast<long long>(i.start));
                for (std::size_t c = 0; c < NC; ++c) { el.f[c] = fbuf[c]; el.ft[c] = ftbuf[c]; }
                ends.push_back(el);
                EndFace er;
                er.level = level; er.idx = static_cast<long long>(i.end); er.side = 1;
                er.cell_flat = static_cast<std::size_t>(base + static_cast<long long>(i.end) - 1);
                for (std::size_t c = 0; c < NC; ++c) { er.f[c] = fbuf[n * NC + c]; er.ft[c] = ftbuf[n * NC + c]; }
                ends.push_back(er);
            }
        });

    // ---- pass B: unique face at a coarse/fine interface --------------------
    // A coarse face at (level L, index i) and the fine face at (level L+1,
    // index 2i) are the same physical face.  Under periodicity the index is
    // taken modulo the number of cells of the level, which is what makes the
    // wrap-around jump (face x = xmin of the coarse side == face x = xmax of the
    // fine side) match as well.  The coarse copy is overwritten with the fine
    // value, for both S2O4 moments (f and f_t).
    xrep.end_faces += static_cast<long long>(ends.size());
    if (!ends.empty())
    {
        auto norm = [&](std::size_t L, long long idx) -> long long
        {
            if (!periodic) return idx;
            const long long N = static_cast<long long>(1) << L;
            long long r = idx % N;
            if (r < 0) r += N;
            return r;
        };
        auto key = [&](std::size_t L, long long idx) { return (static_cast<long long>(L) << 45) + norm(L, idx); };
        std::unordered_map<long long, std::size_t> loc;
        loc.reserve(ends.size() * 2);
        for (std::size_t k = 0; k < ends.size(); ++k) loc[key(ends[k].level, ends[k].idx)] = k;
        for (const auto& e : ends)
        {
            auto it = loc.find(key(e.level + 1, 2 * e.idx));
            if (it == loc.end()) continue;
            const EndFace& fine = ends[it->second];
            xrep.fixed++;
            xrep.max_jump = std::max(xrep.max_jump, std::fabs(fine.f[0] - e.f[0]));
            if (e.side == 0)
                for (std::size_t c = 0; c < NC; ++c)
                {
                    S.fL[stage][e.cell_flat * NC + c]  = fine.f[c];
                    S.ftL[stage][e.cell_flat * NC + c] = fine.ft[c];
                }
            else
                for (std::size_t c = 0; c < NC; ++c)
                {
                    S.fR[stage][e.cell_flat * NC + c]  = fine.f[c];
                    S.ftR[stage][e.cell_flat * NC + c] = fine.ft[c];
                }
        }
    }

    // ---- pass C: update every leaf from the step's initial state -----------
    // Each leaf is written exactly once, so the loop order does not change any
    // result; on a uniform mesh the arithmetic is the one of M3, bit for bit.
    samurai::for_each_cell(
        mesh[mesh_id_t::cells],
        [&](auto& cell)
        {
            const std::size_t fl = static_cast<std::size_t>(cell.index);
            const double dx      = mesh.cell_length(cell.level);
            for (int j = 0; j < 3; ++j)
            {
                double Fm = 0.0, Fp = 0.0;
                for (int k = 0; k <= stage; ++k)
                {
                    Fm += sc.c[stage][k][0] * S.fL[k][fl * NC + j]
                        + sc.c[stage][k][1] * S.ftL[k][fl * NC + j];
                    Fp += sc.c[stage][k][0] * S.fR[k][fl * NC + j]
                        + sc.c[stage][k][1] * S.ftR[k][fl * NC + j];
                }
                qd[fl * NC + j] = q_old[fl * NC + j] + 1.0 / dx * (Fm - Fp);
            }

            // ---- boundary flux of the last stage, for the conservation check
            // The net change of the step is the stage-1 combination alone (both
            // stages start from q_old), so summing it over the cells telescopes
            // to (combination at the left domain face) - (at the right one).
            if (bflux_left)
            {
                const long long ci   = static_cast<long long>(cell.indices[0]);
                const long long ncel = static_cast<long long>(1) << cell.level;
                if (ci == 0)
                    for (int j = 0; j < 3; ++j)
                    {
                        double F = 0.0;
                        for (int k = 0; k <= stage; ++k)
                            F += sc.c[stage][k][0] * S.fL[k][fl * NC + j] + sc.c[stage][k][1] * S.ftL[k][fl * NC + j];
                        bflux_left[j] = F;
                    }
                if (ci + 1 == ncel)
                    for (int j = 0; j < 3; ++j)
                    {
                        double F = 0.0;
                        for (int k = 0; k <= stage; ++k)
                            F += sc.c[stage][k][0] * S.fR[k][fl * NC + j] + sc.c[stage][k][1] * S.ftR[k][fl * NC + j];
                        bflux_right[j] = F;
                    }
            }
        });
    (void)nfaces_glob;
}

} // namespace

int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("1D HGKS (WENO5-AO + GKS + S2O4) on a samurai mesh, uniform arm (M3)", argc, argv);

    std::string case_name = "accuracy", metrics = "", out_csv = "", flux_dump = "";
    std::size_t level = 7;
    double cfl_override = -1.0, tend_override = -1.0;
    int two_level     = 0;
    double x_split_in = -1.0;

    // pitfall 11: --min-level / --max-level / --mr-eps ... are already taken
    app.add_option("--case", case_name, "accuracy | sod | lax")->capture_default_str();
    app.add_option("--level", level, "coarse level L (uniform arm: min_level = max_level = L)")->capture_default_str();
    app.add_option("--two-level", two_level,
                   "1 = static two-level grid: level L for x < x_split, level L+1 for x >= x_split, never adapted")
        ->capture_default_str();
    app.add_option("--x-split", x_split_in, "position of the level jump (<0 = domain midpoint)")->capture_default_str();
    app.add_option("--cfl", cfl_override, "CFL override (<0 = case default)")->capture_default_str();
    app.add_option("--t-end", tend_override, "final time override (<0 = case default)")->capture_default_str();
    app.add_option("--out-csv", out_csv, "final profile CSV (x,density,u,pressure)")->capture_default_str();
    app.add_option("--flux-dump", flux_dump, "CSV of the first step's face fluxes (M3-a)")->capture_default_str();
    app.add_option("--metrics-file", metrics, "JSON metrics output")->capture_default_str();

    SAMURAI_PARSE(argc, argv);

    const CaseDef cs = make_case(case_name);
    const double cfl = (cfl_override > 0.0) ? cfl_override : cs.cfl;
    const double Tf  = (tend_override > 0.0) ? tend_override : cs.t_end;

    const gks::GasModel gas = gks::make_gas_1d(cs.K_dof, cs.c1, cs.c2);
    const double gamma      = gas.gamma;
    const gks::S2O4Coef sc  = gks::s2o4_coefficients();

    const std::size_t lmin = level;
    const std::size_t lmax = level + (two_level ? 1u : 0u);
    const double x_split   = (x_split_in > 0.0) ? x_split_in : 0.5 * (cs.xmin + cs.xmax);

    const samurai::Box<double, dim> box({cs.xmin}, {cs.xmax});
    auto config = samurai::mesh_config<dim, PRED_RADIUS>()
                      .min_level(lmin)
                      .max_level(lmax)
                      .periodic(cs.periodic)
                      .max_stencil_radius(3);
    auto mesh = samurai::mra::make_mesh(box, config);

    // ---- static two-level grid --------------------------------------------
    // mra::make_mesh() always starts uniform at max_level (mr/mesh.hpp:511), so
    // the left half is COARSENED once rather than the right half refined.  The
    // grid is built here and never touched again: no multiresolution adaptation
    // is ever called.  make_graduation() is run so that samurai's own grading
    // rule -- not our arithmetic -- closes the single level jump (with a jump of
    // one level and graduation width 1 it has nothing to add, which is checked
    // by the per-level leaf counts printed below).
    long long n_coarse_leaves = 0, n_fine_leaves = 0;
    if (two_level)
    {
        using mesh_t_local        = std::decay_t<decltype(mesh)>;
        using mesh_id_t           = samurai::MRMeshId;
        const std::uint8_t F_KEEP = static_cast<std::uint8_t>(samurai::CellFlag::keep);
        const std::uint8_t F_CRS  = static_cast<std::uint8_t>(samurai::CellFlag::coarsen);

        auto tag = samurai::make_scalar_field<std::uint8_t>("tag", mesh);
        tag.resize();
        tag.fill(0);
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& c) { tag[c] = (c.center(0) < x_split) ? F_CRS : F_KEEP; });
        auto new_ca = samurai::update_cell_array_from_tag(mesh[mesh_id_t::cells], tag);
        samurai::make_graduation(new_ca,
                                 mesh.domain_pyramid(),
                                 mesh.mpi_neighbourhood(),
                                 mesh.periodicity(),
                                 mesh.graduation_width(),
                                 mesh.max_stencil_radius());
        mesh_t_local new_mesh{new_ca, mesh};
        mesh.swap(new_mesh);
    }

    auto q = samurai::make_vector_field<double, NC>("q", mesh);
    q.resize();
    if (!cs.periodic) samurai::make_bc<Outflow<6>>(q);

    const double dx            = mesh.cell_length(level);
    const double dx_fine       = mesh.cell_length(lmax);
    const long long ncells     = static_cast<long long>(1) << level;
    const long long nfaces     = ncells; // face index runs 0 ... ncells (uniform arm only)

    // ------------------------------- initial condition ---------------------
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               const long long j  = static_cast<long long>(cell.indices[0]);
                               const double dxc   = mesh.cell_length(cell.level);
                               const long long nc = static_cast<long long>(1) << cell.level;
                               double P[3];
                               if (case_name == "accuracy")
                               {
                                   P[0] = sinwave_cell_average(j, dxc);
                                   P[1] = 1.0;
                                   P[2] = 1.0;
                               }
                               else
                               {
                                   const double* Pin = (j < nc / 2) ? cs.PL : cs.PR;
                                   P[0] = Pin[0]; P[1] = Pin[1]; P[2] = Pin[2];
                               }
                               double W[3];
                               hgksr::prim_to_con(P, gamma, W);
                               double* d = q.data() + static_cast<std::size_t>(cell.index) * NC;
                               for (std::size_t c = 0; c < NC; ++c) d[c] = W[c];
                           });

    const std::size_t ntot = mesh.nb_cells() * NC;
    std::vector<double> q_old(ntot, 0.0);

    Stage S;
    for (int st = 0; st < 2; ++st)
    {
        S.fL[st].assign(ntot, 0.0);  S.ftL[st].assign(ntot, 0.0);
        S.fR[st].assign(ntot, 0.0);  S.ftR[st].assign(ntot, 0.0);
    }

    StencilReport rep;
    CrossLevelReport xrep;

    // conservation bookkeeping
    auto total_of = [&](std::array<double, NC>& out)
    {
        out = {0.0, 0.0, 0.0};
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double* d = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   const double dxc = mesh.cell_length(cell.level);
                                   for (std::size_t c = 0; c < NC; ++c) out[c] += d[c] * dxc;
                               });
    };
    std::array<double, NC> tot0{}, tot1{};
    total_of(tot0);
    std::array<double, NC> bacc{0.0, 0.0, 0.0};

    std::array<std::vector<double>, 2> dump_f_st, dump_ft_st;
    const bool want_dump = !flux_dump.empty();
    if (want_dump)
    {
        for (int st = 0; st < 2; ++st)
        {
            dump_f_st[st].assign(static_cast<std::size_t>(nfaces + 1) * NC, 0.0);
            dump_ft_st[st].assign(static_cast<std::size_t>(nfaces + 1) * NC, 0.0);
        }
    }

    // ------------------------------- time loop -----------------------------
    double t = 0.0;
    long long nstep = 0;
    double dt_first = 0.0;
    const auto wall0 = std::chrono::steady_clock::now();

    while (t < Tf)
    {
        // dt exactly as in hgks_1d_uniform.cpp::time_step
        double dt = 1e30;
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double* W = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   double P[3];
                                   hgksr::con_to_prim(W, gamma, P);
                                   const double sp  = std::fabs(P[1]) + std::sqrt(gamma * P[2] / P[0]);
                                   const double dxc = mesh.cell_length(cell.level);
                                   dt = std::min(dt, cfl * dxc / sp);
                               });
        if (t + dt > Tf) dt = Tf - t + 1e-15;
        if (nstep == 0) dt_first = dt;

        {
            const double* s = q.data();
            for (std::size_t k = 0; k < ntot; ++k) q_old[k] = s[k];
        }

        double bl[NC] = {0, 0, 0}, br[NC] = {0, 0, 0};
        for (int stage = 0; stage < 2; ++stage)
        {
            samurai::update_ghost_mr(q);
            const bool last = (stage == 1);
            std::vector<double>* df  = want_dump && nstep == 0 ? &dump_f_st[stage] : nullptr;
            std::vector<double>* dft = want_dump && nstep == 0 ? &dump_ft_st[stage] : nullptr;
            one_stage(q, q_old, S, stage, dt, gas, gamma, sc, rep, xrep, cs.periodic,
                      last ? bl : nullptr, last ? br : nullptr, df, dft, nfaces);
        }
        for (std::size_t c = 0; c < NC; ++c) bacc[c] += bl[c] - br[c];

        t += dt;
        ++nstep;
        if (!std::isfinite(t)) break;
    }
    const auto wall1  = std::chrono::steady_clock::now();
    const double wall = std::chrono::duration<double>(wall1 - wall0).count();

    total_of(tot1);

    // ------------------------------- diagnostics ---------------------------
    // Integral norms.  On a uniform mesh the cell length is an exact power of
    // two times the domain length, so sum(|e| dx)/L reduces to sum(|e|)/N bit
    // for bit and the M3 numbers are reproduced exactly.
    //
    // J2 of the pre-registration: the window is four FINEST cells on each side
    // of a level jump.  A periodic two-level grid has two jumps, the one at
    // x_split and the wrap-around one at x = xmin == xmax; both are measured,
    // separately and as a union (the union is the judged number).
    const double Ldom = cs.xmax - cs.xmin;
    const double half_window = 4.0 * dx_fine;
    double l1 = 0.0, l2 = 0.0, linf = 0.0;
    double err_split = 0.0, err_wrap = 0.0, err_union = 0.0;
    double area_split = 0.0, area_wrap = 0.0, area_union = 0.0;
    std::vector<long long> leaves_per_level(lmax + 2, 0);
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell) { leaves_per_level[cell.level]++; });
    n_coarse_leaves = leaves_per_level[lmin];
    n_fine_leaves   = leaves_per_level[lmax];

    if (case_name == "accuracy")
    {
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const long long j = static_cast<long long>(cell.indices[0]);
                                   const double dxc  = mesh.cell_length(cell.level);
                                   const double ex   = sinwave_cell_average(j, dxc);
                                   const double* Wc  = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   const double d    = std::fabs(Wc[0] - ex);
                                   l1 += d * dxc;
                                   l2 += d * d * dxc;
                                   if (d > linf) linf = d;

                                   const double xc = cell.center(0);
                                   const bool in_s = std::fabs(xc - x_split) < half_window;
                                   const bool in_w = (xc - cs.xmin < half_window) || (cs.xmax - xc < half_window);
                                   if (in_s) { err_split += d * dxc; area_split += dxc; }
                                   if (in_w) { err_wrap  += d * dxc; area_wrap  += dxc; }
                                   if (in_s || in_w) { err_union += d * dxc; area_union += dxc; }
                               });
        l1 /= Ldom;
        l2 = std::sqrt(l2 / Ldom);
    }
    auto share_ratio = [&](double e, double a)
    {
        if (!(l1 > 0.0) || !(a > 0.0)) return std::numeric_limits<double>::quiet_NaN();
        return (e / (l1 * Ldom)) / (a / Ldom);
    };
    const double j2_split = share_ratio(err_split, area_split);
    const double j2_wrap  = share_ratio(err_wrap, area_wrap);
    const double j2_union = share_ratio(err_union, area_union);

    double cons_abs[NC], cons_rel[NC];
    for (std::size_t c = 0; c < NC; ++c)
    {
        cons_abs[c] = std::fabs(tot1[c] - tot0[c] - bacc[c]);
        cons_rel[c] = cons_abs[c] / std::max(1e-300, std::fabs(tot0[c]));
    }

    const long long n_leaves_tot = static_cast<long long>(mesh.nb_cells(samurai::MRMeshId::cells));
    const double wall_per_cell_step =
        (n_leaves_tot > 0 && nstep > 0) ? wall / (static_cast<double>(n_leaves_tot) * static_cast<double>(nstep)) : 0.0;

    std::printf("case=%s level=%zu two_level=%d levels=[%zu,%zu] leaves=%lld (coarse %lld, fine %lld) dx=%.17g steps=%lld t=%.17g\n",
                case_name.c_str(), level, two_level, lmin, lmax, n_leaves_tot, n_coarse_leaves, n_fine_leaves, dx, nstep, t);
    std::printf("  dt_first = %.17g   wall = %.3f s   wall/(cell*step) = %.4e s\n", dt_first, wall, wall_per_cell_step);
    if (case_name == "accuracy")
        std::printf("  L1 = %.6e  L2 = %.6e  Linf = %.6e\n", l1, l2, linf);
    if (two_level)
        std::printf("  J2 error-share/area-share: split %.4f  wrap %.4f  union %.4f   (window = 4 finest cells each side)\n",
                    j2_split, j2_wrap, j2_union);
    std::printf("  cross-level faces: end_faces=%lld fixed_to_fine=%lld max|dF_rho|=%.3e\n",
                xrep.end_faces, xrep.fixed, xrep.max_jump);
    std::printf("  conservation |sum(q)dx change - boundary flux|: rho %.3e  rho_u %.3e  E %.3e  (relative %.3e %.3e %.3e)\n",
                cons_abs[0], cons_abs[1], cons_abs[2], cons_rel[0], cons_rel[1], cons_rel[2]);
    std::printf("  footprint: intervals=%lld short_left=%lld short_right=%lld worst_missing=%d\n",
                rep.intervals, rep.short_left, rep.short_right, rep.worst_missing);

    // ------------------------------- outputs -------------------------------
    if (!out_csv.empty())
    {
        struct Row { double x, rho, u, p; std::size_t level; };
        std::vector<Row> rows;
        rows.reserve(static_cast<std::size_t>(ncells));
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double* W = q.data() + static_cast<std::size_t>(cell.index) * NC;
                                   double P[3];
                                   hgksr::con_to_prim(W, gamma, P);
                                   rows.push_back({cell.center(0), P[0], P[1], P[2], cell.level});
                               });
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.x < b.x; });
        FILE* fp = std::fopen(out_csv.c_str(), "w");
        std::fprintf(fp, "x,density,u,pressure,level\n");
        for (const auto& r : rows) std::fprintf(fp, "%.17g,%.17g,%.17g,%.17g,%zu\n", r.x, r.rho, r.u, r.p, r.level);
        std::fclose(fp);
        std::printf("wrote %s\n", out_csv.c_str());
    }

    if (want_dump)
    {
        FILE* fp = std::fopen(flux_dump.c_str(), "w");
        std::fprintf(fp, "x_face,comp,F_dt_stage0,F_dt2_stage0,F_dt_stage1,F_dt2_stage1\n");
        for (long long f = 0; f <= nfaces; ++f)
        {
            const double xf = cs.xmin + static_cast<double>(f) * dx;
            for (int j = 0; j < 3; ++j)
            {
                double v[4];
                for (int st = 0; st < 2; ++st)
                {
                    const double ff = dump_f_st[st][static_cast<std::size_t>(f) * NC + j];
                    const double ft = dump_ft_st[st][static_cast<std::size_t>(f) * NC + j];
                    v[2 * st]     = ff + 0.5 * ft;
                    v[2 * st + 1] = 0.5 * ff + 0.125 * ft;
                }
                std::fprintf(fp, "%.17g,%d,%.17g,%.17g,%.17g,%.17g\n", xf, j, v[0], v[1], v[2], v[3]);
            }
        }
        std::fclose(fp);
        std::printf("wrote %s (first-step dt = %.17g)\n", flux_dump.c_str(), dt_first);
    }

    if (!metrics.empty())
    {
        std::ofstream os(metrics);
        os.precision(17);
        os << "{\n";
        os << "  \"case\": \"" << case_name << "\",\n";
        os << "  \"level\": " << level << ",\n";
        os << "  \"two_level\": " << two_level << ",\n";
        os << "  \"min_level\": " << lmin << ",\n";
        os << "  \"max_level\": " << lmax << ",\n";
        os << "  \"pred_radius\": " << PRED_RADIUS << ",\n";
        os << "  \"x_split\": " << x_split << ",\n";
        os << "  \"ncells\": " << ncells << ",\n";
        os << "  \"dx\": " << dx << ",\n";
        os << "  \"dx_fine\": " << dx_fine << ",\n";
        os << "  \"cfl\": " << cfl << ",\n";
        os << "  \"t_end\": " << Tf << ",\n";
        os << "  \"t_final\": " << t << ",\n";
        os << "  \"steps\": " << nstep << ",\n";
        os << "  \"dt_first\": " << dt_first << ",\n";
        os << "  \"wall_s\": " << wall << ",\n";
        os << "  \"l1\": " << l1 << ",\n";
        os << "  \"l2\": " << l2 << ",\n";
        os << "  \"linf\": " << linf << ",\n";
        os << "  \"cons_abs\": [" << cons_abs[0] << ", " << cons_abs[1] << ", " << cons_abs[2] << "],\n";
        os << "  \"cons_rel\": [" << cons_rel[0] << ", " << cons_rel[1] << ", " << cons_rel[2] << "],\n";
        os << "  \"stencil_intervals\": " << rep.intervals << ",\n";
        os << "  \"stencil_short_left\": " << rep.short_left << ",\n";
        os << "  \"stencil_short_right\": " << rep.short_right << ",\n";
        os << "  \"stencil_worst_missing\": " << rep.worst_missing << ",\n";
        os << "  \"xface_end_faces\": " << xrep.end_faces << ",\n";
        os << "  \"xface_fixed_to_fine\": " << xrep.fixed << ",\n";
        os << "  \"xface_max_djump_rho\": " << xrep.max_jump << ",\n";
        os << "  \"j2_split\": " << j2_split << ",\n";
        os << "  \"j2_wrap\": " << j2_wrap << ",\n";
        os << "  \"j2_union\": " << j2_union << ",\n";
        os << "  \"err_share_union\": " << (l1 > 0.0 ? err_union / (l1 * Ldom) : 0.0) << ",\n";
        os << "  \"area_share_union\": " << (area_union / Ldom) << ",\n";
        os << "  \"n_coarse_leaves\": " << n_coarse_leaves << ",\n";
        os << "  \"n_fine_leaves\": " << n_fine_leaves << ",\n";
        os << "  \"wall_per_cell_step\": " << wall_per_cell_step << ",\n";
        os << "  \"n_leaves\": " << mesh.nb_cells(samurai::MRMeshId::cells) << "\n";
        os << "}\n";
    }

    samurai::finalize();
    return 0;
}
