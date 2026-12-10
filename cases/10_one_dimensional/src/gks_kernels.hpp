// gks_kernels.hpp -- zero-dependency one-dimensional gas-kinetic-scheme (GKS) kernels.
//
// Scope   : Maxwellian moments (whole and half space), micro-slope inversion,
//           collision times, the six time-integration coefficients, the
//           second-order GKS interface flux (value + time derivative), and the
//           two-stage fourth-order (S2O4) time coefficients.
// Depends : <cmath> only (and <array> for the small fixed-size return types).
// Purity  : every function is `inline`, takes all state through arguments and
//           has no global mutable state, so it is safe to call from an OpenMP
//           parallel region and from a samurai face loop.
//
// Provenance (owner ruling 2026-09-18: the project's code is not going to be
// released, so the earlier "do not reuse a single line" rule was lifted and
// numerical agreement takes priority):
//   Algorithms follow
//     - K. Xu, JCP 171 (2001) 289-335            (BGK scheme, moments, micro-slopes)
//     - X. Ji, F. Zhao, W. Shyy, K. Xu, JCP 356 (2018) 150-173   (two-stage 4th order HGKS)
//     - X. Ji, K. Xu, CiCP 28(2) (2020) 539-590  (WENO-AO based HGKS)
//   and were transcribed from the reference solver `GKS_limiter/gks2d-str`
//   (GPL-3.0), files `fvm_gks1d.cpp` and `gks_basic.cpp`.  Each block carries a
//   "[ref: file routine]" comment naming its origin.  The arithmetic GROUPING
//   of the reference expressions is preserved deliberately (divisions are not
//   turned into multiplications by a reciprocal, accumulation order is kept),
//   so that this kernel is bit-identical to the reference and the M2
//   face-by-face comparison is exact rather than merely close.
//   ⚠️ If the code is ever published, the licence of these routines must be
//   revisited before release; the papers above are cited either way.
//
// Conventions
//   Conservative state W = (rho, rho*U, rho*E) with rho*E the total energy density.
//   "prim" here is the kinetic triple (rho, U, lambda) with lambda = rho/(2p).
//   K is the number of internal degrees of freedom; in 1D gamma = (K+3)/(K+1),
//   so K = 4 gives gamma = 1.4.
//   Flux convention (matches the reference so the two can be compared directly):
//       face_flux().f[j]   = dt   * f_j(0)      (the dt-scaled instantaneous flux)
//       face_flux().f_t[j] = dt^2 * df_j/dt(0)  (the dt^2-scaled flux time derivative)
//   With these two the S2O4 update needs no further multiplication by dt.

#ifndef GKS_KERNELS_HPP
#define GKS_KERNELS_HPP

#include <cmath>
#include <array>

namespace gks {

// ---------------------------------------------------------------- gas model --

struct GasModel {
    double K_dof = 4.0;   // internal degrees of freedom (1D: gamma = (K+3)/(K+1))
    double gamma = 1.4;   // ratio of specific heats, kept consistent with K_dof
    double c1    = 0.0;   // artificial collision-time coefficient, smooth part
    double c2    = 0.0;   // artificial collision-time coefficient, jump part
    double mu    = 0.0;   // dynamic viscosity; mu <= 0 means inviscid (Euler)
};

inline GasModel make_gas_1d(double K_dof, double c1, double c2, double mu = 0.0)
{
    GasModel g;
    g.K_dof = K_dof;
    g.gamma = (K_dof + 3.0) / (K_dof + 1.0);
    g.c1    = c1;
    g.c2    = c2;
    g.mu    = mu;
    return g;
}

// kinetic primitive triple (rho, U, lambda)
struct PrimUL {
    double rho;
    double U;
    double lam;
};

// lambda = rho / (2 p) with p = (gamma-1)(E - rho U^2/2) and gamma-1 = 2/(K+1)
// [ref: gks_basic.cpp Convar_to_ULambda_1d / Lambda]
inline PrimUL convar_to_UL(const double W[3], const GasModel& gas)
{
    PrimUL p;
    p.rho = W[0];
    p.U   = W[1] / W[0];
    p.lam = (gas.K_dof + 1.0) * 0.25 * (W[0] / (W[2] - 0.5 * W[0] * (p.U * p.U)));
    return p;
}

inline double pressure_from_UL(const PrimUL& p) { return 0.5 * p.rho / p.lam; }

// ---------------------------------------------------- Maxwellian moment set --
//
// For a 1D Maxwellian with mean velocity U and lambda,
//   <u^n>      over (-inf, inf)  -> u_whole[n]
//   <u^n>      over ( 0  , inf)  -> u_plus [n]
//   <u^n>      over (-inf, 0  )  -> u_minus[n]
// and the internal-energy variable xi contributes only through the even moments
//   <xi^0> = 1, <xi^2> = K/(2 lambda), <xi^4>, <xi^6>.
// The recursion <u^n> = U <u^{n-1}> + (n-1)/(2 lambda) <u^{n-2}> holds for the
// whole space and for each half space separately.

struct Moments1d {
    double u_whole[10];
    double u_plus [10];
    double u_minus[10];
    double xi_pow [4];   // {1, <xi^2>, <xi^4>, <xi^6>}
};

// [ref: gks_basic.cpp MMDF1d::calcualte_MMDF1d]
inline Moments1d make_moments(double U, double lam, double K_dof)
{
    Moments1d m;
    const double sqrt_lam = std::sqrt(lam);
    const double pi       = 3.14159265358979323846;
    // erfc-based half-space zeroth moments and the Gaussian boundary term
    const double erfc_plus  = std::erfc(-sqrt_lam * U);   // 2 * <1>_{u>0}
    const double erfc_minus = std::erfc( sqrt_lam * U);   // 2 * <1>_{u<0}
    const double gauss      = std::exp(-lam * U * U) / std::sqrt(pi * lam);

    m.u_whole[0] = 1.0;
    m.u_whole[1] = U;
    m.u_plus [0] = 0.5 * erfc_plus;
    m.u_minus[0] = 0.5 * erfc_minus;
    m.u_plus [1] = U * m.u_plus [0] + 0.5 * gauss;
    m.u_minus[1] = U * m.u_minus[0] - 0.5 * gauss;

    // grouping kept as in the reference: (0.5*(n-1))/lam, not 0.5*(n-1)*(1/lam)
    for (int n = 2; n <= 9; ++n) {
        m.u_whole[n] = U * m.u_whole[n - 1] + 0.5 * (n - 1) / lam * m.u_whole[n - 2];
        m.u_plus [n] = U * m.u_plus [n - 1] + 0.5 * (n - 1) / lam * m.u_plus [n - 2];
        m.u_minus[n] = U * m.u_minus[n - 1] + 0.5 * (n - 1) / lam * m.u_minus[n - 2];
    }

    m.xi_pow[0] = 1.0;
    m.xi_pow[1] = 0.5 * K_dof / lam;
    m.xi_pow[2] = 0.25 * (K_dof * K_dof + 2.0 * K_dof) / (lam * lam);
    m.xi_pow[3] = 0.5 * (K_dof + 4.0) / lam * m.xi_pow[2];
    return m;
}

enum class Domain { Whole, Plus, Minus };

// <u^n xi^{2k}> over the requested velocity half space
inline double mom(const Moments1d& m, Domain d, int n, int k)
{
    const double* base = (d == Domain::Whole) ? m.u_whole
                       : (d == Domain::Plus)  ? m.u_plus
                                              : m.u_minus;
    return base[n] * m.xi_pow[k];
}

// Moment of the collision-invariant vector psi = (1, u, (u^2+xi^2)/2) against
// the polynomial (a0 + a1 u + a2 (u^2+xi^2)/2) weighted by u^n xi^{2k}.
// [ref: gks_basic.cpp G / GL / GR]
inline void psi_moment(const Moments1d& m, Domain d, int n, int k,
                       const double a[3], double out[3])
{
    const double M_n0   = mom(m, d, n,     k);
    const double M_n1   = mom(m, d, n + 1, k);
    const double M_n2   = mom(m, d, n + 2, k);
    const double M_n3   = mom(m, d, n + 3, k);
    const double M_n4   = mom(m, d, n + 4, k);
    const double X_n0   = mom(m, d, n,     k + 1);
    const double X_n1   = mom(m, d, n + 1, k + 1);
    const double X_n2   = mom(m, d, n + 2, k + 1);
    const double X2_n0  = mom(m, d, n,     k + 2);

    out[0] = a[0] * M_n0 + a[1] * M_n1 + a[2] * 0.5 * (M_n2 + X_n0);
    out[1] = a[0] * M_n1 + a[1] * M_n2 + a[2] * 0.5 * (M_n3 + X_n1);
    out[2] = 0.5 * (a[0] * (M_n2 + X_n0)
                  + a[1] * (M_n3 + X_n1)
                  + a[2] * 0.5 * (M_n4 + X2_n0 + 2.0 * X_n2));
}

// ------------------------------------------------------------- micro-slopes --
//
// Given the spatial derivative of the conservative vector, dW, at a state
// (rho, U, lambda), solve the 3x3 lower-triangular system
//   dW / rho = < (a0 + a1 u + a2 (u^2+xi^2)/2) psi >
// for a = (a0, a1, a2).  [ref: gks_basic.cpp Microslope]

inline void micro_slope(const double dW[3], const PrimUL& p, double K_dof,
                        double a[3])
{
    // 2 * (E/rho); grouping kept as in the reference
    const double e_tot = p.U * p.U + 0.5 * (K_dof + 1.0) / p.lam;
    const double R3 = dW[2] / p.rho - 0.5 * e_tot * dW[0] / p.rho;
    const double R2 = (dW[1] - p.U * dW[0]) / p.rho;

    a[2] = 4.0 * p.lam * p.lam / (K_dof + 1.0) * (2.0 * R3 - 2.0 * p.U * R2);
    a[1] = 2.0 * p.lam * R2 - p.U * a[2];
    a[0] = dW[0] / p.rho - p.U * a[1] - 0.5 * a[2] * e_tot;
}

// Time micro-slope A from the compatibility condition < (A + u a) g dXi > = 0,
// i.e. solve the same system with right-hand side -rho * <u a psi>.
inline void time_slope(const Moments1d& m, const PrimUL& p, double K_dof,
                       const double a[3], double A_out[3])
{
    double a_u[3];
    psi_moment(m, Domain::Whole, 1, 0, a, a_u);
    const double rhs[3] = { -p.rho * a_u[0], -p.rho * a_u[1], -p.rho * a_u[2] };
    micro_slope(rhs, p, K_dof, A_out);
}

// --------------------------------------------------------- collision times --

// physical (Navier-Stokes) collision time tau = 2 mu lambda / rho
inline double tau_physical(double rho0, double lam0, const GasModel& gas)
{
    return (gas.mu > 0.0) ? (2.0 * gas.mu * lam0 / rho0) : 0.0;
}

// numerical collision time: physical part plus an artificial part that senses a
// pressure jump across the face, p = rho / (2 lambda).
// [ref: gks_basic.cpp Get_Tau]
inline double tau_numerical(double rho_l, double lam_l,
                            double rho_r, double lam_r,
                            double rho0,  double lam0,
                            double dt, const GasModel& gas)
{
    if (gas.mu <= 0.0 && gas.c1 <= 0.0 && gas.c2 <= 0.0) return 0.0;

    const double two_p_l = rho_l / lam_l;
    const double two_p_r = rho_r / lam_r;
    double tau_jump = gas.c2 * std::fabs(two_p_l - two_p_r)
                             / std::fabs(two_p_l + two_p_r);

    if (gas.mu > 0.0) {
        // deviation vs reference: the reference guards a NaN jump term only on
        // the viscous branch; we keep that guard here and nowhere else.
        if (!(tau_jump == tau_jump)) tau_jump = 0.0;
        return tau_jump * dt + 2.0 * gas.mu * lam0 / rho0;
    }
    return gas.c1 * dt + dt * tau_jump;
}

// --------------------------------------------- time-integration coefficients --
//
// Six coefficients obtained by integrating the BGK solution
//   f(t) = (1-e^{-t/tau_n}) g0 + ... over [0, dt].
// t[0..2] multiply the non-equilibrium (initial g^l, g^r) contributions,
// t[3..5] the equilibrium (g0) contributions.
// [ref: fvm_gks1d.cpp GKS() t[0..5]]

struct TimeCoef { double t[6]; };

inline TimeCoef time_coefficients(double dt, double tau, double tau_num)
{
    TimeCoef c;
    const double eta = std::exp(-dt / tau_num);   // tau_num == 0 -> eta == 0
    c.t[0] = tau_num * (1.0 - eta);
    c.t[1] = tau_num * (eta * (dt + tau_num) - tau_num) + tau * tau_num * (eta - 1.0);
    c.t[2] = tau * tau_num * (eta - 1.0);
    c.t[3] = tau_num * eta + dt - tau_num;
    c.t[4] = tau_num * (tau_num - eta * (dt + tau_num) - tau * (eta - 1.0)) - dt * tau;
    c.t[5] = 0.5 * dt * dt - tau * tau_num * (eta - 1.0) - tau * dt;
    return c;
}

// ------------------------------------------------------------- interface flux --

// Everything the flux needs on one face: the two reconstructed one-sided states
// with their spatial derivatives, and the equilibrium (centre) state with its
// spatial derivative.
struct FaceState {
    double wl[3];   // conservative state, left of the face
    double wr[3];   // conservative state, right of the face
    double dwl[3];  // d/dx of wl
    double dwr[3];  // d/dx of wr
    double w0[3];   // equilibrium (collision) state at the face
    double dw0[3];  // d/dx of w0
};

struct FaceFlux {
    double f  [3];  // dt   * f(0)
    double f_t[3];  // dt^2 * df/dt(0)
};

// Second-order GKS flux evaluated twice (over [0,dt] and [0,dt/2]) so that the
// instantaneous flux and its time derivative can be separated:
//   with F(s) = int_0^s f dt and f linear in t,
//   4 F(dt/2) - F(dt)        = dt   * f(0)
//   4 ( F(dt) - 2 F(dt/2) )  = dt^2 * f'(0)
// [ref: fvm_gks1d.cpp GKS(), gks2nd branch]
inline FaceFlux face_flux(const FaceState& s, double dt, const GasModel& gas)
{
    const double Kd = gas.K_dof;

    const PrimUL pl = convar_to_UL(s.wl, gas);
    const PrimUL pr = convar_to_UL(s.wr, gas);
    const PrimUL p0 = convar_to_UL(s.w0, gas);

    const double tau     = tau_physical(p0.rho, p0.lam, gas);
    const double tau_num = tau_numerical(pl.rho, pl.lam, pr.rho, pr.lam,
                                         p0.rho, p0.lam, dt, gas);

    const Moments1d ml = make_moments(pl.U, pl.lam, Kd);
    const Moments1d mr = make_moments(pr.U, pr.lam, Kd);
    const Moments1d m0 = make_moments(p0.U, p0.lam, Kd);

    const double unit[3] = { 1.0, 0.0, 0.0 };

    // --- free-transport (KFVS) pieces: <u psi>_{u>0} from the left, <u psi>_{u<0} from the right
    double glu[3], gru[3];
    psi_moment(ml, Domain::Plus,  1, 0, unit, glu);
    psi_moment(mr, Domain::Minus, 1, 0, unit, gru);

    // --- equilibrium piece: <u psi> over the whole space at the centre state
    double g0u[3];
    psi_moment(m0, Domain::Whole, 1, 0, unit, g0u);

    // --- spatial micro-slopes of the two one-sided states, moments <u^2 psi>
    double al[3], ar[3];
    micro_slope(s.dwl, pl, Kd, al);
    micro_slope(s.dwr, pr, Kd, ar);
    double aluu[3], aruu[3];
    psi_moment(ml, Domain::Plus,  2, 0, al, aluu);
    psi_moment(mr, Domain::Minus, 2, 0, ar, aruu);

    // --- time micro-slopes of the two one-sided states, moments <u psi>
    double Al[3], Ar[3];
    time_slope(ml, pl, Kd, al, Al);
    time_slope(mr, pr, Kd, ar, Ar);
    double Alu[3], Aru[3];
    psi_moment(ml, Domain::Plus,  1, 0, Al, Alu);
    psi_moment(mr, Domain::Minus, 1, 0, Ar, Aru);

    // --- equilibrium spatial and time micro-slopes
    double a0[3];
    micro_slope(s.dw0, p0, Kd, a0);
    double a0uu[3];
    psi_moment(m0, Domain::Whole, 2, 0, a0, a0uu);
    double A0[3];
    time_slope(m0, p0, Kd, a0, A0);
    double A0u[3];
    psi_moment(m0, Domain::Whole, 1, 0, A0, A0u);

    // --- assemble the time-integrated flux over [0, s] for s = dt and s = dt/2.
    // The reference accumulates the six terms in DIFFERENT orders for the two
    // passes (full step: t0, t3, t1, t2, t4, t5; half step: t0..t5).  That order
    // is reproduced term by term so the result is bit-identical.
    double F_full[3], F_half[3];
    {
        const TimeCoef c = time_coefficients(dt, tau, tau_num);
        for (int j = 0; j < 3; ++j) {
            F_full[j] = pl.rho * c.t[0] * glu[j] + pr.rho * c.t[0] * gru[j];
            F_full[j] = F_full[j] + p0.rho * c.t[3] * g0u[j];
            F_full[j] = F_full[j] + pl.rho * c.t[1] * aluu[j] + pr.rho * c.t[1] * aruu[j];
            F_full[j] = F_full[j] + pl.rho * c.t[2] * Alu[j]  + pr.rho * c.t[2] * Aru[j];
            F_full[j] = F_full[j] + p0.rho * c.t[4] * a0uu[j];
            F_full[j] = F_full[j] + p0.rho * c.t[5] * A0u[j];
        }
    }
    {
        const double dt2 = 0.5 * dt;
        const TimeCoef c = time_coefficients(dt2, tau, tau_num);
        for (int j = 0; j < 3; ++j) {
            F_half[j] = pl.rho * c.t[0] * glu[j] + pr.rho * c.t[0] * gru[j];
            F_half[j] = F_half[j] + pl.rho * c.t[1] * aluu[j] + pr.rho * c.t[1] * aruu[j];
            F_half[j] = F_half[j] + pl.rho * c.t[2] * Alu[j]  + pr.rho * c.t[2] * Aru[j];
            F_half[j] = F_half[j] + p0.rho * c.t[3] * g0u[j];
            F_half[j] = F_half[j] + p0.rho * c.t[4] * a0uu[j];
            F_half[j] = F_half[j] + p0.rho * c.t[5] * A0u[j];
        }
    }

    FaceFlux out;
    for (int j = 0; j < 3; ++j) {
        out.f  [j] = 4.0 * F_half[j] - F_full[j];
        out.f_t[j] = 4.0 * (F_full[j] - 2.0 * F_half[j]);
    }
    return out;
}

// The equilibrium (collision) state at a face built from the two one-sided
// states: W0 = rho_l <psi>_{u>0} + rho_r <psi>_{u<0}, and likewise for its
// spatial derivative using the one-sided micro-slopes.
// [ref: fvm_gks1d.cpp Center_collision]
inline void collision_center(const double wl[3], const double dwl[3],
                             const double wr[3], const double dwr[3],
                             const GasModel& gas,
                             double w0[3], double dw0[3])
{
    const double Kd = gas.K_dof;
    const PrimUL pl = convar_to_UL(wl, gas);
    const PrimUL pr = convar_to_UL(wr, gas);
    const Moments1d ml = make_moments(pl.U, pl.lam, Kd);
    const Moments1d mr = make_moments(pr.U, pr.lam, Kd);

    const double unit[3] = { 1.0, 0.0, 0.0 };
    double gl[3], gr[3];
    psi_moment(ml, Domain::Plus,  0, 0, unit, gl);
    psi_moment(mr, Domain::Minus, 0, 0, unit, gr);

    double al[3], ar[3];
    micro_slope(dwl, pl, Kd, al);
    micro_slope(dwr, pr, Kd, ar);
    double axl[3], axr[3];
    psi_moment(ml, Domain::Plus,  0, 0, al, axl);
    psi_moment(mr, Domain::Minus, 0, 0, ar, axr);

    for (int j = 0; j < 3; ++j) {
        w0 [j] = wl[0] * gl [j] + wr[0] * gr [j];
        dw0[j] = wl[0] * axl[j] + wr[0] * axr[j];
    }
}

// ------------------------------------------------- two-stage fourth order ----
//
// Li & Du / Ji et al. S2O4.  With the flux convention above, the update at
// stage n is  W <- W_old + (1/dx) * sum_k ( c[n][k][0] * f_k + c[n][k][1] * f_t_k ).
// The face flux is evaluated with the FULL dt at both stages; the half step of
// stage 0 comes out of the coefficients (0.5 dt f + dt^2 f'/8), so no extra
// multiplication by dt appears anywhere in the update.
//   stage 0:  0.5 f^(0) + (1/8) f_t^(0)
//   stage 1:  1.0 f^(0) + 0 f^(1) + (1/6) f_t^(0) + (1/3) f_t^(1)
// [ref: fvm_gks1d.cpp S2O4]

struct S2O4Coef {
    double c[2][2][2];   // [stage][sub-stage flux index][0 = f, 1 = f_t]
};

inline S2O4Coef s2o4_coefficients()
{
    S2O4Coef s;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 2; ++k) s.c[i][j][k] = 0.0;
    s.c[0][0][0] = 0.5;
    s.c[0][0][1] = 1.0 / 8.0;
    s.c[1][0][0] = 1.0;
    s.c[1][1][0] = 0.0;
    s.c[1][0][1] = 1.0 / 6.0;
    s.c[1][1][1] = 1.0 / 3.0;
    return s;
}

} // namespace gks

#endif // GKS_KERNELS_HPP
