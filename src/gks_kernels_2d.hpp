// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software: you may redistribute it and/or modify it
// under the GNU General Public License, version 3 or any later version.
// This program is distributed WITHOUT ANY WARRANTY; without even the implied
// warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
// Gas-kinetic kernel ported from gks2d-str (X. Ji, GPL-3.0, commit 0636dd0d).
// Mesh and MR operators from samurai 0.33.0 (BSD-3-Clause).
// Original kernel copyright (c) 2022 jixingxing1234 (X. Ji).

// Two-dimensional Maxwellian moments, micro-slope inversion, collision times,
// time-integrated interface fluxes and equilibrium-state constructions.
// Numerical expressions originate in gks2d-str/fvm_gks2d.cpp and gks_basic.cpp;
// [ref: file:line routine] annotations identify the corresponding routines.
// Preserve grouping and summation order when modifying these expressions.
// Algorithms: K. Xu, JCP 171 (2001) 289–335; X. Ji et al., JCP 356 (2018)
// 150–173; X. Ji and K. Xu, CiCP 28(2) (2020) 539–590.
//
// Conventions
//   Conservative state W = (rho, rho*U, rho*V, rho*E).
//   "prim" here is the kinetic quadruple (rho, U, V, lambda), lambda = rho/(2p).
// K is the number of internal degrees of freedom; in 2D gamma = (K+4)/(K+2),
// so K = 3 gives gamma = 1.4. (1D uses K = 4.)
// Flux convention (matches the reference):
// face_flux_2d.f [j] = dt * f_j(0)
// face_flux_2d.f_t[j] = dt^2 * df_j/dt(0)
// so the S2O4 update needs no further multiplication by dt.
// All face quantities are in the FACE-LOCAL frame: the caller rotates the
// state into (normal, tangent) before calling and rotates the flux back
// afterwards, exactly as the reference does with Global_to_Local /
// Local_to_Global.

#ifndef GKS_KERNELS_2D_HPP
#define GKS_KERNELS_2D_HPP

#include <cmath>

// ---------------------------------------------------------------------------
// Force-inline the small kinetic/reconstruction routines in optimized builds.
#ifndef HGKS_KERNEL_INLINE
#  ifdef HGKS_FORCE_INLINE_KERNELS
#    define HGKS_KERNEL_INLINE inline __attribute__((always_inline))
#  else
#    define HGKS_KERNEL_INLINE inline
#  endif
#endif
#include <array>

namespace gks2d {

// ---------------------------------------------------------------- gas model --

// tau_type of the reference; only the two branches the ported cases use are
// implemented (port deviation D2: Sutherland and power-law are not ported).
enum class TauType { Euler, NS };

struct GasModel2d {
    double  K_dof = 3.0;    // internal degrees of freedom (2D: gamma = (K+4)/(K+2))
    double  gamma = 1.4;
    double  c1    = 0.0;    // c1_euler
    double  c2    = 0.0;    // c2_euler
    double  mu    = -1.0;   // Mu; <= 0 means "not given" exactly as in the reference
    TauType tau_type = TauType::Euler;
    // Prandtl-number fix = the reference's globals
    // is_Prandtl_fix / Pr (gks_basic.cpp:8-9, read in GKS2D fvm_gks2d.cpp:3776
    // and :3823). Default false = the reference default: face_flux_2d is then
    // the same token stream as before (the two blocks are skipped).
    bool    prandtl_fix = false;
    double  Pr          = 1.0;
    // The heat-flux correction includes the tangential moment a0yuv so that
    // qs is the full Chapman–Enskog heat flux <c_x |c|^2/2 f1>. This extends
    // gks2d-str/fvm_gks2d.cpp:3779/:3826, which omits that moment.
};

inline GasModel2d make_gas_2d(double K_dof, double c1, double c2,
                              TauType tt = TauType::Euler,
                              double mu = -1.0)
{
    GasModel2d g;
    g.K_dof    = K_dof;
    g.gamma    = (K_dof + 4.0) / (K_dof + 2.0);
    g.c1       = c1;
    g.c2       = c2;
    g.mu       = mu;
    g.tau_type = tt;
    return g;
}

// kinetic primitive quadruple (rho, U, V, lambda)
struct PrimUVL {
    double rho;
    double U;
    double V;
    double lam;
};

// [ref: gks_basic.cpp:512 Convar_to_ULambda_2d, gks_basic.cpp:475 Lambda]
//   Lambda = (K+2)*0.25*( rho / (rhoE - 0.5*rho*(U^2+V^2)) )
HGKS_KERNEL_INLINE PrimUVL convar_to_UVL(const double W[4], const GasModel2d& gas)
{
    PrimUVL p;
    p.rho = W[0];
    p.U   = W[1] / W[0];
    p.V   = W[2] / W[0];
    p.lam = (gas.K_dof + 2.0) * 0.25
            * (W[0] / (W[3] - 0.5 * W[0] * (p.U * p.U + p.V * p.V)));
    return p;
}


// --------------------------------------------------- Maxwellian moment set --
//
// [ref: gks_basic.cpp:137 MMDF::calcualte_MMDF]
// u is the FACE-NORMAL velocity, v the tangential one. Half spaces are taken
// in u only; v and xi always integrate over the whole space.
// uwhole[i] = <u^i>, uplus[i] = <u^i>_{u>0}, uminus[i] = <u^i>_{u<0}
// vwhole[j] = <v^j>, xi2 = <xi^2>, xi4 = <xi^4>
// Table indices i,j run 0..6 and the xi power index k runs 0..2.
//
// GROUPING NOTE: the reference forms uminus[0] = 1 - uplus[0],
// uminus[1] = u - uplus[1] and uminus[i] = uwhole[i] - uplus[i] (i>=2), and it
// builds the whole-space product table as uvxi = upvxi + unvxi rather than
// uwhole[i]*vwhole[j]*xi^k. Those two are NOT the same double. Both are
// reproduced here.

struct Moments2d {
    double uwhole[7];
    double uplus [7];
    double uminus[7];
    double vwhole[7];
    double xi2;
    double xi4;
};

// [ref: gks_basic.cpp:488 Alpha / :494 Beta]
HGKS_KERNEL_INLINE double moment_alpha(double lambda, double u) { return std::erfc(std::sqrt(lambda) * u); }
HGKS_KERNEL_INLINE double moment_beta (double lambda, double u)
{
    const double pi = 3.14159265358979323846;
    return std::exp(-lambda * u * u) / std::sqrt(pi * lambda);
}

inline Moments2d make_moments_2d(double u, double v, double lambda, double K_dof)
{
    Moments2d m;
    m.uwhole[0] = 1;
    m.uwhole[1] = u;
    m.uplus [0] = 0.5 * moment_alpha(lambda, -u);
    m.uminus[0] = 1.0 - m.uplus[0];
    m.uplus [1] = u * m.uplus[0] + 0.5 * moment_beta(lambda, u);
    m.uminus[1] = u - m.uplus[1];
    const double overlambda = 1.0 / lambda;
    for (int i = 2; i <= 6; i++) {
        m.uwhole[i] = u * m.uwhole[i - 1] + 0.5 * (i - 1) * overlambda * m.uwhole[i - 2];
    }
    for (int i = 2; i <= 6; i++) {
        m.uplus [i] = u * m.uplus[i - 1] + 0.5 * (i - 1) * overlambda * m.uplus[i - 2];
        m.uminus[i] = m.uwhole[i] - m.uplus[i];
    }
    m.vwhole[0] = 1;
    m.vwhole[1] = v;
    for (int i = 2; i <= 6; i++) {
        m.vwhole[i] = v * m.vwhole[i - 1] + 0.5 * (i - 1) * overlambda * m.vwhole[i - 2];
    }
    m.xi2 = 0.5 * K_dof * overlambda;
    m.xi4 = 0.25 * (K_dof * K_dof + 2 * K_dof) * overlambda * overlambda;
    return m;
}

enum class Domain2d { Whole, Plus, Minus };

// m.upvxi / m.unvxi / m.uvxi of the reference, computed on demand with the
// reference's own grouping. The reference leaves entries with i+j+2k > 6
// uninitialised; the flux never reads those, and here they are simply defined.
HGKS_KERNEL_INLINE double mom2(const Moments2d& m, Domain2d d, int i, int j, int k)
{
    const double xi = (k == 0) ? 1.0 : ((k == 1) ? m.xi2 : m.xi4);
    if (d == Domain2d::Plus)  return (k == 0) ? m.uplus [i] * m.vwhole[j]
                                              : m.uplus [i] * m.vwhole[j] * xi;
    if (d == Domain2d::Minus) return (k == 0) ? m.uminus[i] * m.vwhole[j]
                                              : m.uminus[i] * m.vwhole[j] * xi;
    // Whole: the reference stores uvxi = upvxi + unvxi, not uwhole*vwhole*xi.
    if (k == 0) return m.uplus[i] * m.vwhole[j] + m.uminus[i] * m.vwhole[j];
    return m.uplus[i] * m.vwhole[j] * xi + m.uminus[i] * m.vwhole[j] * xi;
}

// Moment of psi = (1, u, v, (u^2+v^2+xi^2)/2) against the polynomial
// (a0 + a1 u + a2 v + a3 (u^2+v^2+xi^2)/2) weighted by u^nu v^nv xi^{2 nxi}.
// [ref: fvm_gks2d.cpp:103 G_address / :114 GL_address / :125 GR_address]
inline void psi_moment_2d(const Moments2d& m, Domain2d d,
                          int nu, int nv, int nxi,
                          const double a[4], double psi[4])
{
    #define M_(I, J, Kk) mom2(m, d, (I), (J), (Kk))
    psi[0] = a[0] * M_(nu, nv, nxi) + a[1] * M_(nu + 1, nv, nxi)
           + a[2] * M_(nu, nv + 1, nxi)
           + a[3] * 0.5 * (M_(nu + 2, nv, nxi) + M_(nu, nv + 2, nxi) + M_(nu, nv, nxi + 1));
    psi[1] = a[0] * M_(nu + 1, nv, nxi) + a[1] * M_(nu + 2, nv, nxi)
           + a[2] * M_(nu + 1, nv + 1, nxi)
           + a[3] * 0.5 * (M_(nu + 3, nv, nxi) + M_(nu + 1, nv + 2, nxi) + M_(nu + 1, nv, nxi + 1));
    psi[2] = a[0] * M_(nu, nv + 1, nxi) + a[1] * M_(nu + 1, nv + 1, nxi)
           + a[2] * M_(nu, nv + 2, nxi)
           + a[3] * 0.5 * (M_(nu + 2, nv + 1, nxi) + M_(nu, nv + 3, nxi) + M_(nu, nv + 1, nxi + 1));
    psi[3] = 0.5 * (a[0] * (M_(nu + 2, nv, nxi) + M_(nu, nv + 2, nxi) + M_(nu, nv, nxi + 1)) +
                    a[1] * (M_(nu + 3, nv, nxi) + M_(nu + 1, nv + 2, nxi) + M_(nu + 1, nv, nxi + 1)) +
                    a[2] * (M_(nu + 2, nv + 1, nxi) + M_(nu, nv + 3, nxi) + M_(nu, nv + 1, nxi + 1)) +
                    a[3] * 0.5 * (M_(nu + 4, nv, nxi) + M_(nu, nv + 4, nxi) + M_(nu, nv, nxi + 2)
                                + 2 * M_(nu + 2, nv + 2, nxi) + 2 * M_(nu + 2, nv, nxi + 1)
                                + 2 * M_(nu, nv + 2, nxi + 1)));
    #undef M_
}

// ------------------------------------------------------------ micro-slopes --
//
// Solve the 4x4 lower-triangular system  der/rho = < (a0 + a1 u + a2 v + a3 e) psi >
// for a = (a0,a1,a2,a3). The reference has two byte-identical copies of this
// routine, `A` (gks_basic.cpp:286) and `A_point` (fvm_gks2d.cpp:91); only one
// is transcribed here (port deviation D3: the duplicate is not reproduced,
// the expressions are identical line for line).
HGKS_KERNEL_INLINE void micro_slope_2d(const double der[4], const PrimUVL& p, double K_dof,
                           double a[4])
{
    double R4, R3, R2;
    const double overden = 1.0 / p.rho;
    R4 = der[3] * overden
       - 0.5 * (p.U * p.U + p.V * p.V + 0.5 * (K_dof + 2) / p.lam) * der[0] * overden;
    R3 = (der[2] - p.V * der[0]) * overden;
    R2 = (der[1] - p.U * der[0]) * overden;
    a[3] = (4.0 / (K_dof + 2)) * p.lam * p.lam * (2 * R4 - 2 * p.U * R2 - 2 * p.V * R3);
    a[2] = 2 * p.lam * R3 - p.V * a[3];
    a[1] = 2 * p.lam * R2 - p.U * a[3];
    a[0] = der[0] * overden - p.U * a[1] - p.V * a[2]
         - 0.5 * a[3] * (p.U * p.U + p.V * p.V + 0.5 * (K_dof + 2) / p.lam);
}

// --------------------------------------------------- first-order moment set --
//
// [ref: gks_basic.cpp:224 MMDF1st::calcualte_MMDF1st]
// A shorter table used ONLY by Center_5th_normal's line-averaged collision.
// Note the reference builds uminus[0] FIRST here (opposite to MMDF), so the
// two tables are not bitwise equal; both orders are reproduced as written.

struct Moments2dFirst {
    double uwhole[4];
    double uplus [4];
    double uminus[4];
    double vwhole[3];
    double xi2;
};

inline Moments2dFirst make_moments_2d_first(double u, double v, double lambda, double K_dof)
{
    Moments2dFirst m;
    m.uwhole[0] = 1.0;
    m.uwhole[1] = u;
    m.uminus[0] = 0.5 * moment_alpha(lambda, u);
    m.uplus [0] = 1.0 - m.uminus[0];
    const double beta = moment_beta(lambda, u);
    m.uplus [1] = u * m.uplus [0] + 0.5 * beta;
    m.uminus[1] = u * m.uminus[0] - 0.5 * beta;
    const double overlambda = 1.0 / lambda;
    for (int i = 2; i <= 3; i++) {
        m.uwhole[i] = u * m.uwhole[i - 1] + 0.5 * (i - 1) * overlambda * m.uwhole[i - 2];
    }
    for (int i = 2; i <= 3; i++) {
        m.uplus [i] = u * m.uplus[i - 1] + 0.5 * (i - 1) * overlambda * m.uplus[i - 2];
        m.uminus[i] = m.uwhole[i] - m.uplus[i];
    }
    m.vwhole[0] = 1;
    m.vwhole[1] = v;
    for (int i = 2; i <= 2; i++) {
        m.vwhole[i] = v * m.vwhole[i - 1] + 0.5 * (i - 1) * overlambda * m.vwhole[i - 2];
    }
    m.xi2 = 0.5 * K_dof * overlambda;
    return m;
}

// Equilibrium state built by letting the two one-sided Maxwellians collide:
// W0 = rho_l <psi>_{u>0} + rho_r <psi>_{u<0}.
// [ref: gks_basic.cpp:260 Collision(MMDF) / :269 Collision(MMDF1st)]
inline void collision_2d(double w0[4], double rho_l, double rho_r,
                         const Moments2d& m2, const Moments2d& m3)
{
    w0[0] = rho_l * m2.uplus[0] + rho_r * m3.uminus[0];
    w0[1] = rho_l * m2.uplus[1] + rho_r * m3.uminus[1];
    w0[2] = rho_l * m2.vwhole[1] * m2.uplus[0] + rho_r * m3.vwhole[1] * m3.uminus[0];
    w0[3] = 0.5 * rho_l * (m2.uplus[2] + m2.uplus[0] * m2.vwhole[2] + m2.uplus[0] * m2.xi2) +
            0.5 * rho_r * (m3.uminus[2] + m3.uminus[0] * m3.vwhole[2] + m3.uminus[0] * m3.xi2);
}

inline void collision_2d(double w0[4], double rho_l, double rho_r,
                         const Moments2dFirst& m2, const Moments2dFirst& m3)
{
    w0[0] = rho_l * m2.uplus[0] + rho_r * m3.uminus[0];
    w0[1] = rho_l * m2.uplus[1] + rho_r * m3.uminus[1];
    w0[2] = rho_l * m2.vwhole[1] * m2.uplus[0] + rho_r * m3.vwhole[1] * m3.uminus[0];
    w0[3] = 0.5 * rho_l * (m2.uplus[2] + m2.uplus[0] * m2.vwhole[2] + m2.uplus[0] * m2.xi2) +
            0.5 * rho_r * (m3.uminus[2] + m3.uminus[0] * m3.vwhole[2] + m3.uminus[0] * m3.xi2);
}

// -------------------------------------------------------- collision times --

// [ref: gks_basic.cpp:310 Get_Tau_NS] (Euler and NS branches only; the
// viscosity is given as the dynamic viscosity Mu, the reference's Nu input is
// not used by any case)
HGKS_KERNEL_INLINE double tau_physical_2d(double density0, double lambda0, const GasModel2d& gas)
{
    if (gas.tau_type == TauType::Euler) return 0.0;
    // NS
    if (gas.mu > 0.0) return 2.0 * gas.mu * lambda0 / density0;
    return 0.0;
}

// [ref: gks_basic.cpp:340 Get_Tau] (Euler and NS branches only)
HGKS_KERNEL_INLINE double tau_numerical_2d(double density_left, double density_right, double density0,
                               double lambda_left, double lambda_right, double lambda0,
                               double dt, const GasModel2d& gas)
{
    if (gas.tau_type == TauType::Euler) {
        if (gas.c1 <= 0 && gas.c2 <= 0) return 0.0;
        const double C = gas.c2 * std::fabs(density_left / lambda_left - density_right / lambda_right)
                                / std::fabs(density_left / lambda_left + density_right / lambda_right);
        return gas.c1 * dt + dt * C;
    }
    // NS
    double tau_n = gas.c2 * std::fabs(density_left / lambda_left - density_right / lambda_right)
                          / std::fabs(density_left / lambda_left + density_right / lambda_right) * dt;
    if (tau_n != tau_n) tau_n = 0.0;
    if (gas.mu > 0.0) return tau_n + 2.0 * gas.mu * lambda0 / density0;
    return 0.0;
}

// ------------------------------------------------------------- face state --
//
// Everything one Gauss point of one face needs. `w0/dw0x/dw0y` is the
// equilibrium (centre) state; depending on the g0 reconstruction it is either
// supplied by the caller (Center_5th_* route) or rebuilt inside the flux from
// the two one-sided states (Center_all_collision_multi route).

struct FaceState2d {
    double wl [4];   double wr [4];    // one-sided conservative states
    double dwlx[4];  double dwrx[4];   // d/dn of the one-sided states
    double dwly[4];  double dwry[4];   // d/dt (tangential) of the one-sided states
    double w0  [4];                    // equilibrium state
    double dw0x[4];  double dw0y[4];   // its normal / tangential derivatives
};

struct FaceFlux2d {
    double f  [4];   // dt * f(0)
    double f_t[4];   // dt^2 * df/dt(0)
};

// [ref: fvm_gks2d.cpp:3048 Center_all_collision_2d_multi] (the centre state
// rebuilt from the two one-sided states) is done inside face_flux_2d when
// rebuild_center is set.
// The line-averaged variant used by Center_5th_normal: only the equilibrium
// STATE is built (with the short MMDF1st table), the normal derivative comes
// from a central difference supplied by the caller.
// [ref: fvm_gks2d.cpp:2997 Center_5th_normal]
inline void center_collision_line_2d(const double wl[4], const double wr[4],
                                     const GasModel2d& gas, double w0[4])
{
    const PrimUVL pl = convar_to_UVL(wl, gas);
    const PrimUVL pr = convar_to_UVL(wr, gas);
    const Moments2dFirst ml = make_moments_2d_first(pl.U, pl.V, pl.lam, gas.K_dof);
    const Moments2dFirst mr = make_moments_2d_first(pr.U, pr.V, pr.lam, gas.K_dof);
    collision_2d(w0, pl.rho, pr.rho, ml, mr);
}

// --------------------------------------------------------------- the fluxes --

// Full second-order GKS flux at one Gauss point.
// [ref: fvm_gks2d.cpp:3490 GKS2D]
//
// `rebuild_center`: the reference does the Center_all_collision_2d_multi work
// INSIDE GKS2D when the global g0reconstruction_2D_tangent happens to be
// Center_all_collision_multi. That global test is replaced by this explicit
// flag (part of port deviation D1). Passing true reproduces the reference's
// riemann_problem_2d configuration exactly, including the fact that the centre
// derivatives are overwritten.
//
// Not ported (port deviation D2): the kfvs1st_2d / kfvs2nd_2d / gks1st_2d
// degenerate branches and the S1O1 early return. The Prandtl fix IS ported
// since (gas.prandtl_fix, the two blocks marked [ref: :3776] and
// [ref: :3823] below, verbatim floating-point grouping).
inline FaceFlux2d face_flux_2d(FaceState2d& s, double dt, const GasModel2d& gas,
                               bool rebuild_center)
{
    const double Kd = gas.K_dof;
    double Flux[2][4];

    double convar_left[4], convar_right[4], convar0[4];
    for (int i = 0; i < 4; ++i) {
        convar_left [i] = s.wl[i];
        convar_right[i] = s.wr[i];
    }
    PrimUVL pl = convar_to_UVL(convar_left,  gas);
    PrimUVL pr = convar_to_UVL(convar_right, gas);

    const Moments2d ml = make_moments_2d(pl.U, pl.V, pl.lam, Kd);
    const Moments2d mr = make_moments_2d(pr.U, pr.V, pr.lam, Kd);

    if (rebuild_center) {
        collision_2d(s.w0, pl.rho, pr.rho, ml, mr);
        double alx_t[4], arx_t[4];
        micro_slope_2d(s.dwlx, pl, Kd, alx_t);
        micro_slope_2d(s.dwrx, pr, Kd, arx_t);
        double al0x_t[4], ar0x_t[4];
        psi_moment_2d(ml, Domain2d::Plus,  0, 0, 0, alx_t, al0x_t);
        psi_moment_2d(mr, Domain2d::Minus, 0, 0, 0, arx_t, ar0x_t);

        double aly_t[4], ary_t[4];
        micro_slope_2d(s.dwly, pl, Kd, aly_t);
        micro_slope_2d(s.dwry, pr, Kd, ary_t);
        double al0y_t[4], ar0y_t[4];
        psi_moment_2d(ml, Domain2d::Plus,  0, 0, 0, aly_t, al0y_t);
        psi_moment_2d(mr, Domain2d::Minus, 0, 0, 0, ary_t, ar0y_t);

        for (int var = 0; var < 4; ++var) {
            s.dw0x[var] = pl.rho * al0x_t[var] + pr.rho * ar0x_t[var];
            s.dw0y[var] = pl.rho * al0y_t[var] + pr.rho * ar0y_t[var];
        }
    }

    for (int i = 0; i < 4; ++i) convar0[i] = s.w0[i];
    PrimUVL p0 = convar_to_UVL(convar0, gas);

    double tau     = tau_physical_2d(p0.rho, p0.lam, gas);
    double tau_num = tau_numerical_2d(pl.rho, pr.rho, p0.rho, pl.lam, pr.lam, p0.lam, dt, gas);
    double eta = std::exp(-dt / tau_num);    // tau_num == 0 -> eta == 0
    double t[10];
    t[0] = tau_num * (1 - eta);
    t[1] = tau_num * (eta * (dt + tau_num) - tau_num) + tau * tau_num * (eta - 1);
    t[2] = tau * tau_num * (eta - 1);
    t[3] = tau_num * eta + dt - tau_num;
    t[4] = tau_num * (tau_num - eta * (dt + tau_num) - tau * (eta - 1)) - dt * tau;
    t[5] = 0.5 * dt * dt - tau * tau_num * (eta - 1) - tau * dt;

    const double unit[4] = { 1, 0.0, 0.0, 0.0 };

    double glu[4], gru[4];
    psi_moment_2d(ml, Domain2d::Plus,  1, 0, 0, unit, glu);
    psi_moment_2d(mr, Domain2d::Minus, 1, 0, 0, unit, gru);

    for (int i = 0; i < 4; i++)
        Flux[0][i] = pl.rho * t[0] * glu[i] + pr.rho * t[0] * gru[i];

    const Moments2d m0 = make_moments_2d(p0.U, p0.V, p0.lam, Kd);
    double g0u[4];
    psi_moment_2d(m0, Domain2d::Whole, 1, 0, 0, unit, g0u);

    for (int i = 0; i < 4; i++)
        Flux[0][i] = Flux[0][i] + p0.rho * t[3] * g0u[i];

    double der1xleft[4], der1xright[4], der1yleft[4], der1yright[4];
    for (int i = 0; i < 4; i++) {
        der1xleft [i] = s.dwlx[i];
        der1xright[i] = s.dwrx[i];
        der1yleft [i] = s.dwly[i];
        der1yright[i] = s.dwry[i];
    }

    double alx[4];  micro_slope_2d(der1xleft,  pl, Kd, alx);
    double alxuul[4]; psi_moment_2d(ml, Domain2d::Plus, 2, 0, 0, alx, alxuul);

    double arx[4];  micro_slope_2d(der1xright, pr, Kd, arx);
    double arxuur[4]; psi_moment_2d(mr, Domain2d::Minus, 2, 0, 0, arx, arxuur);

    double aly[4];  micro_slope_2d(der1yleft,  pl, Kd, aly);
    double alyuvl[4]; psi_moment_2d(ml, Domain2d::Plus, 1, 1, 0, aly, alyuvl);

    double ary[4];  micro_slope_2d(der1yright, pr, Kd, ary);
    double aryuvr[4]; psi_moment_2d(mr, Domain2d::Minus, 1, 1, 0, ary, aryuvr);

    for (int i = 0; i < 4; i++)
        Flux[0][i] = Flux[0][i] + t[1] * (pl.rho * (alxuul[i] + alyuvl[i])
                                        + pr.rho * (arxuur[i] + aryuvr[i]));

    double alxu[4], alyv[4], arxu[4], aryv[4];
    psi_moment_2d(ml, Domain2d::Whole, 1, 0, 0, alx, alxu);
    psi_moment_2d(mr, Domain2d::Whole, 1, 0, 0, arx, arxu);
    psi_moment_2d(ml, Domain2d::Whole, 0, 1, 0, aly, alyv);
    psi_moment_2d(mr, Domain2d::Whole, 0, 1, 0, ary, aryv);

    double Al[4], Ar[4], der_AL[4], der_AR[4];
    for (int i = 0; i < 4; i++) {
        der_AL[i] = -pl.rho * (alxu[i] + alyv[i]);
        der_AR[i] = -pr.rho * (arxu[i] + aryv[i]);
    }
    micro_slope_2d(der_AL, pl, Kd, Al);
    micro_slope_2d(der_AR, pr, Kd, Ar);

    double Alul[4], Arur[4];
    psi_moment_2d(ml, Domain2d::Plus,  1, 0, 0, Al, Alul);
    psi_moment_2d(mr, Domain2d::Minus, 1, 0, 0, Ar, Arur);

    for (int i = 0; i < 4; i++)
        Flux[0][i] = Flux[0][i] + t[2] * (pl.rho * Alul[i] + pr.rho * Arur[i]);

    double a0x[4], der1[4];
    for (int i = 0; i < 4; i++) der1[i] = s.dw0x[i];
    micro_slope_2d(der1, p0, Kd, a0x);
    double a0xu[4];  psi_moment_2d(m0, Domain2d::Whole, 1, 0, 0, a0x, a0xu);
    double a0xuu[4]; psi_moment_2d(m0, Domain2d::Whole, 2, 0, 0, a0x, a0xuu);

    double a0y[4], dery[4];
    for (int i = 0; i < 4; i++) dery[i] = s.dw0y[i];
    micro_slope_2d(dery, p0, Kd, a0y);
    double a0yv[4];  psi_moment_2d(m0, Domain2d::Whole, 0, 1, 0, a0y, a0yv);
    double a0yuv[4]; psi_moment_2d(m0, Domain2d::Whole, 1, 1, 0, a0y, a0yuv);

    for (int i = 0; i < 4; i++)
        Flux[0][i] = Flux[0][i] + p0.rho * t[4] * (a0xuu[i] + a0yuv[i]);

    double derA0[4];
    for (int i = 0; i < 4; i++) derA0[i] = -p0.rho * (a0xu[i] + a0yv[i]);
    double A0[4];  micro_slope_2d(derA0, p0, Kd, A0);
    double A0u[4]; psi_moment_2d(m0, Domain2d::Whole, 1, 0, 0, A0, A0u);
    for (int i = 0; i < 4; i++)
        Flux[0][i] = Flux[0][i] + p0.rho * t[5] * (A0u[i]);

    // [ref: fvm_gks2d.cpp:3776-3782] Prandtl fix (Xu 2001), full step.
    // prim0[0..2] = (rho, U, V) of the reference = p0.rho, p0.U, p0.V; tau is
    // the PHYSICAL collision time (Get_Tau_NS), not tau_num.
    if (gas.prandtl_fix) {
        double qs;
            qs = (a0xuu[3] + a0yuv[3] + A0u[3]) - p0.U * (a0xuu[1] + a0yuv[1] + A0u[1]) - p0.V * (a0xuu[2] + a0yuv[2] + A0u[2]);
        qs *= -p0.rho * tau * dt;
        Flux[0][3] += (1.0 / gas.Pr - 1.0) * qs;
    }

    // ---- second pass over [0, dt/2]; the reference RE-EVALUATES tau_num with
    // dt2 (it is proportional to dt), so this is not a pure coefficient change.
    {
        const double dt2 = 0.5 * dt;
        tau_num = tau_numerical_2d(pl.rho, pr.rho, p0.rho, pl.lam, pr.lam, p0.lam, dt2, gas);
        eta = std::exp(-dt2 / tau_num);
        t[0] = tau_num * (1 - eta);
        t[1] = tau_num * (eta * (dt2 + tau_num) - tau_num) + tau * tau_num * (eta - 1);
        t[2] = tau * tau_num * (eta - 1);
        t[3] = tau_num * eta + dt2 - tau_num;
        t[4] = tau_num * (tau_num - eta * (dt2 + tau_num) - tau * (eta - 1)) - dt2 * tau;
        t[5] = 0.5 * dt2 * dt2 - tau * tau_num * (eta - 1) - tau * dt2;

        for (int i = 0; i < 4; i++) {
            Flux[1][i] = t[0] * (pl.rho * glu[i] + pr.rho * gru[i]);
            Flux[1][i] = Flux[1][i] + t[1] * (pl.rho * (alxuul[i] + alyuvl[i])
                                            + pr.rho * (arxuur[i] + aryuvr[i]));
            Flux[1][i] = Flux[1][i] + t[2] * (pl.rho * Alul[i] + pr.rho * Arur[i]);
            Flux[1][i] = Flux[1][i] + p0.rho * t[3] * g0u[i];
            Flux[1][i] = Flux[1][i] + p0.rho * t[4] * (a0xuu[i] + a0yuv[i]);
            Flux[1][i] = Flux[1][i] + p0.rho * t[5] * (A0u[i]);
        }

        // [ref: fvm_gks2d.cpp:3823-3829] Prandtl fix, half step (tau unchanged)
        if (gas.prandtl_fix) {
            double qs;
                qs = (a0xuu[3] + a0yuv[3] + A0u[3]) - p0.U * (a0xuu[1] + a0yuv[1] + A0u[1]) - p0.V * (a0xuu[2] + a0yuv[2] + A0u[2]);
            qs *= -p0.rho * tau * 0.5 * dt;
            Flux[1][3] += (1.0 / gas.Pr - 1.0) * qs;
        }
    }

    FaceFlux2d out;
    for (int i = 0; i < 4; i++) {
        out.f  [i] = (4.0 * Flux[1][i] - Flux[0][i]);
        out.f_t[i] = 4.0 * (Flux[0][i] - 2.0 * Flux[1][i]);
    }
    return out;
}

// Smooth-flow GKS flux at one Gauss point: only the equilibrium state
// contributes (no g^l / g^r free-transport part), eta is hard-wired to 0 and
// tau_num = tau.
// [ref: fvm_gks2d.cpp:3331 GKS2D_smooth]
//
// VERBATIM NOTE, do not "fix": the reference's half-step coefficient is
// t[4] = dt2 * tau; (fvm_gks2d.cpp:3466)
// while the full-step one is
// t[4] = -dt * tau; (fvm_gks2d.cpp:3355)
// i.e. the half step has the OPPOSITE sign. For the ported accuracy test
// tau_type = Euler and Mu = 0, so tau == 0 and the term vanishes either way;
// the sign is reproduced as written so the comparison stays exact if anyone
// later switches that case to NS. Recorded as port deviation D4.
inline FaceFlux2d face_flux_2d_smooth(const FaceState2d& s, double dt, const GasModel2d& gas)
{
    const double Kd = gas.K_dof;
    double Flux[2][4];

    double convar0[4];
    for (int i = 0; i < 4; i++) convar0[i] = s.w0[i];
    PrimUVL p0 = convar_to_UVL(convar0, gas);

    const double tau     = tau_physical_2d(p0.rho, p0.lam, gas);
    const double tau_num = tau;
    const double eta     = 0.0;
    double t[10];
    t[0] = tau_num * (1 - eta);
    t[1] = tau_num * (eta * (dt + tau_num) - tau_num) + tau * tau_num * (eta - 1);
    t[2] = tau * tau_num * (eta - 1);
    t[3] = dt;
    t[4] = -dt * tau;
    t[5] = 0.5 * dt * dt - tau * dt;

    const double unit[4] = { 1, 0.0, 0.0, 0.0 };

    for (int i = 0; i < 4; i++) Flux[0][i] = 0.0;

    const Moments2d m0 = make_moments_2d(p0.U, p0.V, p0.lam, Kd);
    double g0u[4];
    psi_moment_2d(m0, Domain2d::Whole, 1, 0, 0, unit, g0u);
    for (int i = 0; i < 4; i++) Flux[0][i] = Flux[0][i] + p0.rho * t[3] * g0u[i];

    double a0x[4], der1[4];
    for (int i = 0; i < 4; i++) der1[i] = s.dw0x[i];
    micro_slope_2d(der1, p0, Kd, a0x);
    double a0xu[4];  psi_moment_2d(m0, Domain2d::Whole, 1, 0, 0, a0x, a0xu);
    double a0xuu[4]; psi_moment_2d(m0, Domain2d::Whole, 2, 0, 0, a0x, a0xuu);

    double a0y[4], dery[4];
    for (int i = 0; i < 4; i++) dery[i] = s.dw0y[i];
    micro_slope_2d(dery, p0, Kd, a0y);
    double a0yv[4];  psi_moment_2d(m0, Domain2d::Whole, 0, 1, 0, a0y, a0yv);
    double a0yuv[4]; psi_moment_2d(m0, Domain2d::Whole, 1, 1, 0, a0y, a0yuv);

    for (int i = 0; i < 4; i++)
        Flux[0][i] = Flux[0][i] + p0.rho * t[4] * (a0xuu[i] + a0yuv[i]);

    double derA0[4];
    for (int i = 0; i < 4; i++) derA0[i] = -p0.rho * (a0xu[i] + a0yv[i]);
    double A0[4];  micro_slope_2d(derA0, p0, Kd, A0);
    double A0u[4]; psi_moment_2d(m0, Domain2d::Whole, 1, 0, 0, A0, A0u);
    for (int i = 0; i < 4; ++i)
        Flux[0][i] = Flux[0][i] + p0.rho * t[5] * (A0u[i]);

    {
        const double dt2 = 0.5 * dt;
        t[3] = dt2;
        t[4] = dt2 * tau;                       // verbatim; see the note above
        t[5] = 0.5 * dt2 * dt2 - tau * dt2;
        for (int i = 0; i < 4; i++) {
            Flux[1][i] = 0.0;
            Flux[1][i] = Flux[1][i] + p0.rho * t[3] * g0u[i];
            Flux[1][i] = Flux[1][i] + p0.rho * t[4] * (a0xuu[i] + a0yuv[i]);
            Flux[1][i] = Flux[1][i] + p0.rho * t[5] * (A0u[i]);
        }
    }

    FaceFlux2d out;
    for (int i = 0; i < 4; i++) {
        out.f  [i] = (4.0 * Flux[1][i] - Flux[0][i]);
        out.f_t[i] = 4.0 * (Flux[0][i] - 2.0 * Flux[1][i]);
    }
    return out;
}

// ------------------------------------------------- Gauss points on a face ----
//
// [ref: fvm_gks2d.cpp:20 SetGuassPoint] 1 and 2 points, plus the 3-point
// Gauss-Legendre rule (not in the reference solver).
struct GaussRule {
    int    n;
    double loc[3];
    double weight[3];
};

inline GaussRule gauss_rule(int gausspoint)
{
    GaussRule g;
    g.n = gausspoint;
    if (gausspoint == 1) { g.loc[0] = 0.0; g.weight[0] = 1.0; }
    if (gausspoint == 2) {
        g.loc[0] = -std::sqrt(1.0 / 3.0); g.loc[1] = -g.loc[0];
        g.weight[0] = 0.5;                g.weight[1] = 0.5;
    }
    // Three-point Gauss-Legendre on [-1,1] rescaled to weights summing to one.
    // NOT in the reference solver: added to price the face-quadrature
    // order (2 points integrate cubics exactly -> O(h^4) face average).
    if (gausspoint == 3) {
        g.loc[0] = -std::sqrt(3.0 / 5.0); g.loc[1] = 0.0;       g.loc[2] = -g.loc[0];
        g.weight[0] = 5.0 / 18.0;         g.weight[1] = 4.0 / 9.0; g.weight[2] = 5.0 / 18.0;
    }
    return g;
}

// ------------------------------------------------------- order-reduce test --
// [ref: fvm_gks2d.cpp:4407 Check_Order_Reduce_by_Lambda_2D]
inline bool order_reduce_by_lambda_2d(const double convar[4], double K_dof)
{
    const double u = convar[1] / convar[0];
    const double v = convar[2] / convar[0];
    const double lambda = (K_dof + 2.0) * 0.25
                        * (convar[0] / (convar[3] - 0.5 * convar[0] * (u * u + v * v)));
    return (lambda <= 0.0 || (lambda == lambda) == false);
}

} // namespace gks2d

#endif // GKS_KERNELS_2D_HPP
