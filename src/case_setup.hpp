// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Run options and test cases.
//
// RunOpts holds what input_file.hpp reads from one .in file. Config holds the
// scheme and domain of one case: the presets below transcribe the reference
// code gks2d-str (accuracy_test.cpp, riemann_problem.cpp, fvm_gks2d.cpp), and
// resolve_case() applies the per-input choices (CFL, Gauss points, viscosity,
// Prandtl number, centre reconstruction, scheme order). mesh_levels() turns
// finest_cells and levels into samurai's level range and scaling factor.
//
// Two leaf schemes share the mesh, the adaptation, the prediction and the
// coarse/fine correction: HGKS (order 5: WENO5, gas-kinetic flux at two Gauss
// points per face, S2O4) in every case, and, for the vortex of Liu, Xing & Li
// (case vortex_liu, input key order = 2), the second-order GKS of gks2d-str
// (van Leer or central slopes, one Gauss point, third-order centre state,
// smooth flux, S1O2).

#pragma once

#include "parallel.hpp"

namespace
{
// ---------------------------------------------------------------- options --
enum class CaseKind
{
    Accuracy,  // sine-wave transport, [ref: accuracy_test.cpp sinwave_2d]
    Vortex,    // isentropic vortex
    Riemann,   // Lax-Liu configuration 3 (case = riemann)
    Dmr,       // double Mach reflection
    Shear,     // double shear layer (Minion & Brown thin layer)
    ShearWave, // periodic viscous shear wave
    VShock     // viscous shock tube (Daru & Tenaud), Re 200 or 1000
};

// Löhner indicator (paper Sect. 2.7): MPI-AMRVAC refine_criterion 3 on the
// variables `vars` (r = rho, u, v, p), combined as a weighted sum (AMRVAC) or
// as the maximum over the variables (FLASH, combine = 1).
struct LoOpts
{
    int                 on      = 0;
    double              eps     = 0.02;  // the noise filter epsilon of the indicator (input_file: 0.01)
    double              rref    = 0.4;   // refine above r
    double              rcrs    = 0.05;  // coarsen below r_c = r/4
    std::string         vars    = "r";
    std::vector<double> wts;             // AMRVAC w_refine_weight, one per variable
    int                 combine = 0;     // 0 = weighted sum, 1 = maximum over the variables
};

struct RunOpts
{
    std::string case_name = "accuracy"; // written to the JSON "case" field
    CaseKind    kind      = CaseKind::Accuracy;
    long long   ncells    = 40;   // cells per direction at the finest level
    int         nlev      = 0;    // number of coarser levels below the finest one
    int         adapt     = 0;    // 1 = adaptive (Harten MR or Löhner)
    int         two_level = 0;    // 1 = static two-level mesh (one level jump at x = mid)
    double      eps       = 1e-4; // MR tolerance
    int         adapt_every = 1;
    long long   max_steps   = 0;    // 0 = run to the final time
    double      cfl_override   = -1.0;
    int         gauss_override = -1;
    int         amr_buffer = 0;      // Löhner buffer band (cells of the feature level)
    LoOpts      lo;
    double      reynolds    = -1.0;  // shock tube: mu = 1/Re
    int         reflux_mode = 0;     // coarse/fine correction ablation, see reflux.hpp
    std::string dump, tag;
    std::vector<double>      dump_times;
    std::vector<std::string> dump_times_s; // the tokens as typed, used in the file name
    double      prandtl   = -1.0;
    std::string g0_center = "default"; // "5th": centre state by fifth-order reconstruction
    std::string sw_regime;             // shear_wave: layer | tube
    int         pp_flux   = 0;         // positivity-preserving flux limiter
    double      vx_box    = -1.0;
    std::string vx_scheme = "smooth";
    double      t_stop    = -1.0;      // final time set by the case (vortex_liu); <= 0: the preset's
    int         order     = 5;         // leaf scheme: 5 = HGKS, 2 = second-order GKS (vortex_liu)
    bool        central_slope = false; // order 2, slope_limiter = none: central slopes
};

// MR regularity of Harten's criterion (paper: 1, the default of samurai)
constexpr double MR_REGULARITY = 1.0;

// ------------------------------------------------------------------- scheme --
enum class BcKind
{
    Outflow, // zeroth-order extrapolation (Riemann problem)
    Wall,    // viscous shock tube: no-slip adiabatic walls, symmetry plane on top
    Dmr      // double Mach reflection boundary set
};

struct Config
{
    double   CFL    = 0.5;
    double   tstop  = 0.0;
    int      stages = 2;
    double   timecoefficient[2][2][2];
    int      gausspoint = 2;
    bool     periodic         = true;
    bool     smooth_flux      = true;  // GKS2D_smooth (equilibrium part only)
    bool     center_from_flux = false; // centre state rebuilt inside the flux by collision
    WenoType weno = WenoType::Linear;
    ReconVar rvar = ReconVar::Conservative;
    gks2d::GasModel2d gas;
    double   gauss_loc[NGAUSS_MAX], gauss_weight[NGAUSS_MAX];
    double   xmin = 0.0, xmax = 2.0, ymin = 0.0, ymax = 2.0;
    double   Lx = 2.0, Ly = 2.0;
    BcKind   bc = BcKind::Outflow;
    int      reflux_mode = 0; // coarse/fine correction ablation (see apply_reflux); 0 = production
    int      order = 5;              // 5 = HGKS; 2 = second-order GKS (flux_stage.hpp, gks2_row)
    bool     central_slope = false;  // order 2: central instead of van Leer slopes
};

// [ref: fvm_gks2d.cpp:4010 S2O4_2D]
void set_s2o4(Config& c)
{
    for (int i = 0; i < 2; i++)
    {
        for (int j = 0; j < 2; j++)
        {
            for (int k = 0; k < 2; k++)
            {
                c.timecoefficient[i][j][k] = 0.0;
            }
        }
    }
    c.stages                   = 2;
    c.timecoefficient[0][0][0] = 0.5;
    c.timecoefficient[0][0][1] = 1.0 / 8.0;
    c.timecoefficient[1][0][0] = 1.0;
    c.timecoefficient[1][1][0] = 0.0;
    c.timecoefficient[1][0][1] = 1.0 / 6.0;
    c.timecoefficient[1][1][1] = 1.0 / 3.0;
}

// [ref: fvm_gks2d.cpp:3995 S1O2_2D] one stage, W^{n+1} = W^n + sum over the faces
// of (f + f_t / 2): with the smooth flux's f = 4F(dt/2) - F(dt) and f_t =
// 4(F(dt) - 2F(dt/2)) this is the time integral F(dt) over the full step.
void set_s1o2(Config& c)
{
    for (int i = 0; i < 2; i++)
    {
        for (int j = 0; j < 2; j++)
        {
            for (int k = 0; k < 2; k++)
            {
                c.timecoefficient[i][j][k] = 0.0;
            }
        }
    }
    c.stages                   = 1;
    c.timecoefficient[0][0][0] = 1.0;
    c.timecoefficient[0][0][1] = 0.5;
}

void set_gauss(Config& c, int n)
{
    c.gausspoint             = n;
    const gks2d::GaussRule g = gks2d::gauss_rule(n);
    for (int i = 0; i < n; i++)
    {
        c.gauss_loc[i]    = g.loc[i];
        c.gauss_weight[i] = g.weight[i];
    }
}

// ------------------------------------------------------------ case presets --

// [ref: accuracy_test.cpp:255 sinwave_2d]
Config make_accuracy_config()
{
    Config c;
    c.xmin = 0.0;
    c.xmax = 2.0;
    c.ymin = 0.0;
    c.ymax = 2.0;
    c.Lx = 2.0;
    c.Ly = 2.0;
    c.CFL   = 0.5;
    c.tstop = 2.0;
    c.periodic = true;
    c.gas       = gks2d::make_gas_2d(3.0, 0.0, 0.0, gks2d::TauType::Euler, 0.0);
    c.gas.gamma = 1.4;
    c.weno             = WenoType::Linear;
    c.rvar             = ReconVar::Conservative;
    c.smooth_flux      = true;
    c.center_from_flux = false;
    set_gauss(c, 2);
    set_s2o4(c);
    return c;
}

// Isentropic vortex: the smooth-test scheme of make_accuracy_config; the box
// size is set by resolve_case (vortex 20, vortex_liu 10), final time 10
// (vortex_liu: 2, Liu, Xing & Li, Adv. Aerodyn. 8:26 (2026) Sect. 3.1).
Config make_vortex_config()
{
    Config c = make_accuracy_config();
    c.xmin   = 0.0;
    c.xmax   = 10.0;
    c.ymin   = 0.0;
    c.ymax   = 10.0;
    c.Lx     = 10.0;
    c.Ly     = 10.0;
    c.tstop  = 10.0;
    return c;
}

// Production shock-capturing scheme [ref: riemann_problem.cpp:174
// riemann_problem_2d]: WENO-Z on characteristic variables, general GKS flux
// with the centre rebuilt by collision, C1 = 0.05, C2 = 1, one Gauss point.
// Domain and data: Lax-Liu configuration 3 with the corner at (0.8, 0.8) on
// [0,1]^2 and final time 0.8, Example 2 of Mi et al. 2026 CPC 110413 (Eq. 23).
Config make_riemann_config()
{
    Config c;
    c.xmin = 0.0;
    c.xmax = 1.0;
    c.ymin = 0.0;
    c.ymax = 1.0;
    c.Lx = 1.0;
    c.Ly = 1.0;
    c.CFL   = 0.5;
    c.tstop = 0.8;
    c.periodic = false;
    c.gas       = gks2d::make_gas_2d(3.0, 0.05, 1.0, gks2d::TauType::Euler, -1.0);
    c.gas.gamma = 1.4;
    c.weno             = WenoType::Z;
    c.rvar             = ReconVar::Characteristic;
    c.smooth_flux      = false;
    c.center_from_flux = true;
    set_gauss(c, 1);
    set_s2o4(c);
    return c;
}

// Double Mach reflection, Woodward & Colella 1984 sec. IVc (data in namespace
// dmr below): the production scheme with two Gauss points per face.
Config make_dmr_config()
{
    Config c = make_riemann_config();
    c.xmin   = 0.0;
    c.xmax   = 4.0;
    c.ymin   = 0.0;
    c.ymax   = 1.0;
    c.Lx     = 4.0;
    c.Ly     = 1.0;
    c.tstop  = 0.2;
    c.bc     = BcKind::Dmr;
    set_gauss(c, 2);
    return c;
}

inline double effective_mu(double reynolds)
{
    if (reynolds > 0.0)
    {
        return 1.0 / reynolds;
    }
    return -1.0;
}

// Double shear layer, Minion & Brown, JCP 138 (1997) 734-765, thin layer,
// figures at t = 0.6; the viscosity nu = 1e-4 (rho = 1, so mu = nu) is set by
// resolve_case.
constexpr double SHEAR_NU = 1e-4;
Config make_shear_config()
{
    Config c;
    c.xmin = 0.0;  c.xmax = 1.0;
    c.ymin = 0.0;  c.ymax = 1.0;
    c.Lx   = 1.0;  c.Ly   = 1.0;
    c.CFL      = 0.5;
    c.tstop    = 0.6;
    c.periodic = true;
    c.gas       = gks2d::make_gas_2d(3.0, 0.05, 1.0, gks2d::TauType::Euler, -1.0);
    c.gas.gamma = 1.4;
    c.weno             = WenoType::Z;
    c.rvar             = ReconVar::Characteristic;
    c.smooth_flux      = false;
    c.center_from_flux = true;
    set_gauss(c, 2);
    set_s2o4(c);
    return c;
}

// Periodic diagonal shear wave with constant dynamic viscosity,
// u = -v = (U0/sqrt 2) sin(2 pi (x + y)).
// regime layer: rho0 = 1, p0 = 100, U0 = 0.1, CFL 0.5 (collision time mu/p well
// below the time step, as in the double shear layer); regime tube: rho0 = 2,
// p0 = 0.1, U0 = 0.02, CFL 0.365 (collision time well above the time step,
// which follows the viscous limit, as in the low-pressure part of the shock tube).
constexpr double SHEAR_WAVE_MU = 0.002;
namespace shear_wave
{
double rho0 = 1.0, p0 = 100.0, u0 = 0.1;
}
Config make_shear_wave_config(const std::string& regime)
{
    Config c = make_shear_config();
    c.tstop  = 2.0;
    if (regime == "tube")
    {
        shear_wave::rho0 = 2.0;
        shear_wave::p0   = 0.1;
        shear_wave::u0   = 0.02;
        c.CFL            = 0.365;
    }
    c.gas.tau_type = gks2d::TauType::NS;
    c.gas.mu       = SHEAR_WAVE_MU;
    return c;
}

// Viscous shock tube, Daru & Tenaud, Computers & Fluids 38(3) (2009) 664-676,
// sec. 3: domain [0,1] x [0,0.5] (the lower half of the tube), no-slip
// adiabatic walls at x = 0, x = 1, y = 0, symmetry at y = 0.5, t_end = 1;
// mu = 1/Re, Pr = 0.73 (input_file.hpp).
Config make_vshock_config()
{
    Config c;
    c.xmin = 0.0;  c.xmax = 1.0;
    c.ymin = 0.0;  c.ymax = 0.5;
    c.Lx   = 1.0;  c.Ly   = 0.5;
    c.CFL      = 0.5;
    c.tstop    = 1.0;
    c.periodic = false;
    c.bc       = BcKind::Wall;
    c.gas       = gks2d::make_gas_2d(3.0, 0.05, 1.0, gks2d::TauType::Euler, -1.0);
    c.gas.gamma = 1.4;
    c.weno             = WenoType::Z;
    c.rvar             = ReconVar::Characteristic;
    c.smooth_flux      = false;
    c.center_from_flux = true;
    set_gauss(c, 2);
    set_s2o4(c);
    return c;
}

// ---------------------------------------------------- double Mach reflection --
// Woodward & Colella, JCP 54 (1984) 115, sec. IVc, p.136: domain [0,4] x [0,1];
// Mach 10 shock in air (gamma = 1.4) at 60 degrees to the x axis through
// (1/6, 0); pre-shock rho = 1.4, p = 1 (at rest); post-shock rho = 8,
// p = 116.5, |u| = 8.25 along the shock normal (cos 30, -sin 30).
// Boundaries: bottom y = 0: post-shock for x < 1/6, reflecting wall beyond;
// left: post-shock; right: zero gradient; top: the exact incident shock, its
// foot x_s = 1/6 + (y + 20 t)/sqrt(3) taken on y = 1 at time bc_time (t in an
// adaptation and in the first stage, t + dt/2 in the second stage).
namespace dmr
{
constexpr double X0 = 1.0 / 6.0;
bool   on       = false;
double bc_time  = 0.0;
double post[4]  = {0.0, 0.0, 0.0, 0.0}; // conservative
double pre[4]   = {0.0, 0.0, 0.0, 0.0};
inline double shock_x(double y, double t)
{
    return X0 + (y + 20.0 * t) / std::sqrt(3.0);
}
inline void set_states(double gamma)
{
    const double Ppost[4] = {8.0, 4.125 * std::sqrt(3.0), -4.125, 116.5}; // 8.25 (cos 30, -sin 30)
    const double Ppre[4]  = {1.4, 0.0, 0.0, 1.0};
    hgks2d::primvar_to_convar_2d(post, Ppost, gamma);
    hgks2d::primvar_to_convar_2d(pre, Ppre, gamma);
}
} // namespace dmr

// Isentropic vortex box: period L and centre (L/2, L/2), set from vortex_box.
namespace vortex
{
double L = 10.0, x0 = 5.0, y0 = 5.0;
}

// ------------------------------------------------- per-input resolution ----
// The scheme and physics of one input: the case preset plus the input's choices.
// mu_eff is the dynamic viscosity of the flux (<= 0: inviscid).
struct CaseSetup
{
    Config c;
    double mu_eff = -1.0;
};

CaseSetup resolve_case(const RunOpts& O)
{
    CaseSetup S;
    Config&   c = S.c;
    switch (O.kind)
    {
        case CaseKind::ShearWave: c = make_shear_wave_config(O.sw_regime); break;
        case CaseKind::Vortex: c = make_vortex_config(); break;
        case CaseKind::Dmr: c = make_dmr_config(); break;
        case CaseKind::VShock: c = make_vshock_config(); break;
        case CaseKind::Shear: c = make_shear_config(); break;
        case CaseKind::Riemann: c = make_riemann_config(); break;
        case CaseKind::Accuracy: c = make_accuracy_config(); break;
    }
    if (O.kind == CaseKind::Vortex)
    {
        if (O.t_stop > 0.0)
        {
            c.tstop = O.t_stop;
        }
        c.xmax     = O.vx_box;
        c.ymax     = O.vx_box;
        c.Lx       = O.vx_box;
        c.Ly       = O.vx_box;
        vortex::L  = O.vx_box;
        vortex::x0 = 0.5 * O.vx_box;
        vortex::y0 = 0.5 * O.vx_box;
        std::printf("# vortex: box [0,%g]^2, centre (%g,%g), t_stop %g\n", O.vx_box, vortex::x0, vortex::y0, c.tstop);
        // vortex_scheme prod / prod-cc: the production scheme of the shock cases
        // (prod-cc: with the fifth-order centre built by the caller)
        if (O.vx_scheme == "prod" || O.vx_scheme == "prod-cc")
        {
            c.gas              = gks2d::make_gas_2d(3.0, 0.05, 1.0, gks2d::TauType::Euler, -1.0);
            c.gas.gamma        = 1.4;
            c.weno             = WenoType::Z;
            c.rvar             = ReconVar::Characteristic;
            c.smooth_flux      = false;
            c.center_from_flux = true;
            c.CFL              = 0.5;
            set_gauss(c, 2);
            set_s2o4(c);
            std::printf("# vortex: production scheme (WENO-Z, characteristic, general GKS flux, centre from flux, C1 = 0.05, C2 = 1, 2 Gauss points, CFL 0.5)\n");
            if (O.vx_scheme == "prod-cc")
            {
                c.center_from_flux = false;
                std::printf("# vortex: variant %s (C1 = %g, C2 = %g, weno %s, centre %s)\n", O.vx_scheme.c_str(), c.gas.c1,
                            c.gas.c2, c.weno == WenoType::Linear ? "linear" : "Z", c.center_from_flux ? "from flux" : "5th-order caller-built");
            }
        }
        // order = 2: the second-order setting of gks2d-str (boundary_layer.cpp,
        // cylinder.cpp): Vanleer_normal/_tangent, one Gauss point,
        // Center_3rd_normal/_tangent, GKS2D_smooth, S1O2_2D
        if (O.order == 2)
        {
            c.order         = 2;
            c.central_slope = O.central_slope;
            set_gauss(c, 1);
            set_s1o2(c);
            std::printf("# vortex: second-order GKS (%s slopes, 1 Gauss point, third-order centre state, smooth flux, S1O2)\n",
                        c.central_slope ? "central" : "van Leer");
        }
    }
    // Navier-Stokes: shock tube (mu = 1/Re), shear layer (nu = 1e-4, rho = 1),
    // shear wave (mu = 0.002); every other case stays Euler.
    S.mu_eff = effective_mu(O.reynolds);
    if (O.kind == CaseKind::ShearWave)
    {
        S.mu_eff = c.gas.mu;
    }
    if (O.kind == CaseKind::Shear)
    {
        S.mu_eff = SHEAR_NU;
        std::printf("# shear2d: Minion & Brown thin layer, nu = %g (Re = %g)\n", SHEAR_NU, 1.0 / SHEAR_NU);
    }
    if (S.mu_eff > 0.0)
    {
        c.gas.tau_type = gks2d::TauType::NS;
        c.gas.mu       = S.mu_eff;
    }
    if (O.cfl_override > 0.0)
    {
        c.CFL = O.cfl_override;
    }
    c.reflux_mode = O.reflux_mode;
    if (O.gauss_override > 0)
    {
        set_gauss(c, O.gauss_override);
    }
    // Prandtl-number fix of the heat flux (Xu 2001; [ref: fvm_gks2d.cpp:3776/:3823],
    // with the tangential moment a0yuv, see gks_kernels_2d.hpp). Viscous cases only.
    if (O.prandtl > 0.0 && O.prandtl != 1.0)
    {
        c.gas.prandtl_fix = true;
        c.gas.Pr          = O.prandtl;
        std::printf("# Prandtl fix on: Pr = %g (Xu 2001, full heat flux incl. the tangential moment a0yuv)\n", O.prandtl);
    }
    // g0_center = 5th (shear layer, shear wave): the centre state is built by
    // the caller for every face, center_5th_normal_face + center_5th_multi
    // (= the reference Center_5th_normal / Center_5th_Multi), with the
    // Center_5th_tangent fallback rule of one_stage.
    if (O.g0_center == "5th")
    {
        c.center_from_flux = false;
        std::printf("# g0 centre: fifth-order central reconstruction (reference Center_5th_normal/_tangent)\n");
    }
    std::printf("# resolved physics: CFL=%.17g gauss_points=%d final_time=%.17g gamma=%.17g mu=%.17g\n",
                c.CFL, c.gausspoint, c.tstop, c.gas.gamma, S.mu_eff);
    return S;
}

// ------------------------------------------------------------ mesh levels --
// cell_length = scaling_factor / 2^level. N = finest_cells = m * 2^p with m odd
// gives scaling_factor = (xmax - xmin)/m and max_level = p (e.g. N = 200 on a
// box of length 2: levels 0..3 with 25, 50, 100, 200 cells per direction), so
// the physical cell size equals (xmax - xmin)/N exactly. A non-square box
// moves factors of two into m until both extents hold whole cells.
struct MeshLevels
{
    std::size_t lmin = 0, lmax = 0;
    double      scaling = 0.0;
};

MeshLevels mesh_levels(const RunOpts& O, const Config& c)
{
    long long   m = O.ncells;
    std::size_t p = 0;
    while (m % 2 == 0 && p < 20)
    {
        m /= 2;
        ++p;
    }
    if (static_cast<std::size_t>(O.nlev) > p)
    {
        throw std::runtime_error("levels too large for this grid: " + std::to_string(O.ncells) + " has only " + std::to_string(p)
                                 + " factors of two");
    }
    const double aspect = (c.ymax - c.ymin) / (c.xmax - c.xmin);
    while (std::fabs(aspect * static_cast<double>(m) - std::round(aspect * static_cast<double>(m))) > 1e-12)
    {
        if (p == 0)
        {
            throw std::runtime_error("grid " + std::to_string(O.ncells) + " cannot tile this domain: aspect "
                                     + std::to_string(aspect) + " needs more factors of two");
        }
        m *= 2;
        --p;
    }
    if (static_cast<std::size_t>(O.nlev) > p)
    {
        throw std::runtime_error("levels too large after the aspect-ratio correction: " + std::to_string(O.ncells)
                                 + " leaves only " + std::to_string(p) + " levels on this domain");
    }
    MeshLevels L;
    L.lmax    = p;
    L.lmin    = p - static_cast<std::size_t>(O.nlev);
    L.scaling = (c.xmax - c.xmin) / static_cast<double>(m);
    // samurai's multiresolution mesh cannot start at level 0 (its prediction
    // ghost construction accesses level-1 with unsigned indices); a uniform
    // level-0 mesh is fine.
    if (L.lmax != L.lmin && L.lmin == 0)
    {
        throw std::runtime_error("levels " + std::to_string(O.nlev) + " would put the coarsest level at 0, which samurai's "
                                 "multiresolution mesh cannot carry; this domain leaves " + std::to_string(p)
                                 + " levels, so use levels " + std::to_string(p - 1) + " or fewer, or a larger finest_cells");
    }
    return L;
}
} // namespace
