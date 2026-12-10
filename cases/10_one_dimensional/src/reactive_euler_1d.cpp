// ============================================================================
// reactive_euler_1d.cpp
//
// One-dimensional reacting Euler (q = rho, rho u, E, rho Y) on a samurai
// multiresolution mesh, with the THINC admission criterion of the frozen
// CMR-SA-TENO6 code ported onto samurai's detail field.
//
// Stage 1-2 of docs/samurai_phase1/PREREG_detonation_1d_samurai.md.
//
//   space   characteristic WENO5-ZI (Tang, ZAMM 105:e202300040 (2025), lambda=4,
//           formula copied from code/active/Face_Fluxes.h::weno5_zi) on the Roe
//           eigenspace of (rho, rho u, Etilde), Etilde = E - q0 rho Y, with the
//           species slot carrying the lambda=u Riemann invariant Y
//           (code/active/Face_Fluxes.h::v1_characteristic_face_states)
//   flux    HLLC, Davis wave speeds, species upwinded on the contact
//           (code/active/HLLC_Solver.h::hllc_flux)
//   sharpen THINC(beta) + BVD on the entropy (and optionally the species)
//           characteristic field (code/active/Face_Fluxes.h::thinc_cell_recon,
//           v1_char_thinc_bvd_side)
//   gate    admission criterion of paper/restart_2026-09-04/sec3_scheme_zh.tex
//           Eqs.(gatebox),(gamp),(greopen),(gshape):
//             (G_amp or G_xs) and G_shape,
//             eta_c = 0.01, alpha_c = 2.3, k_max = 2, c_th = 0.3, Delta = 1e-14
//   time    SSP-RK3, CFL 0.5, Strang R(dt/2) A(dt) R(dt/2) with the reaction
//           substep integrated exactly at frozen temperature
//           (code/active/Time_Int.h::react_half_step)
//   mesh    samurai MRMesh, one 4-component field, ONE combined adaptation
//           threshold with relative_detail(true) (PREREG sec.2)
//
// Built on code/candidate/samurai_port/advection_1d_weno5.cpp (M3/M4): the
// WENO-ZI kernel, the stencil-footprint hard check and the detail read-out are
// reused verbatim.
//
// Coordinates are the FOLDED ones of the legacy code (Init_Domain.h header):
// x' = (x - x_min)/L_dom in [0,1], t' = t/L_dom, the primitive state is
// invariant and only the reaction rate picks up the factor L_dom.  Front
// positions are therefore directly comparable with the frozen-code numbers in
// CASE_STATUS.md and sec5_results_zh.tex.
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <samurai/algorithm.hpp>
#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/algorithm/update_fields.hpp>
#include <samurai/cell_flag.hpp>
#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/io/hdf5.hpp>
#include <samurai/mesh_config.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/mr/operators.hpp>
#include <samurai/samurai.hpp>
#include <samurai/subset/node.hpp>

static constexpr std::size_t NC = 4; // rho, rho*u, E, rho*Y

// Multiresolution prediction radius of the MESH operator (new cells and
// cross-level ghosts).  samurai 0.33.0 refuses radius 2 at compile time
// (update_outer_ghost.hpp static_assert <= 1); the 41-line patch of
// samurai_update_outer_ghost_radius2.patch lifts it to 2, installed as
// install_p5/.  The DETAIL is measured with the frozen code's 5-point operator
// either way -- this switch only makes the mesh operator match it.
#ifndef PRED_RADIUS
#define PRED_RADIUS 1
#endif

// ---------------------------------------------------------------------------
// Zeroth-order extrapolation boundary condition, one repeat of the boundary
// cell into every ghost layer.  Copied from the pattern of
// ~/samurai_eval/samurai-euler/euler/bc.hpp::OutflowImpl (samurai ships
// Neumann<1>, which fills a single layer only; the WENO+THINC footprint needs
// four).  This is the "transmissive / zero-gradient" boundary the legacy code
// uses for the detonation cases (bc = 2).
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

template <std::size_t StencilSize = 8>
struct Outflow
{
    template <class Field>
    using impl_t = OutflowImpl<StencilSize, Field>;
};

// ---------------------------------------------------------------------------
// Physical constants of the run (set from the case table, then global)
// ---------------------------------------------------------------------------
struct Chem
{
    double gam   = 1.4;
    double q0    = 0.0;
    double tign  = 0.0;
    double rate  = 0.0;   // already folded by L_dom
    int    model = 0;     // 0 off, 1 Arrhenius K=K0 exp(-Tign/T), 2 Heaviside K=(1/xi) H(T-Tign)
};
static Chem CH;

static inline double pressure_of(const double* q)
{
    return (CH.gam - 1.0) * (q[2] - 0.5 * q[1] * q[1] / q[0] - CH.q0 * q[3]);
}

// code/active/Control_Parameters.h::chem_rate_of_state
static inline double rate_of_state(const double* q)
{
    if (CH.model == 0) return 0.0;
    const double rho = q[0];
    if (!(rho > 0.0)) return 0.0;
    const double p = pressure_of(q);
    if (!(p > 0.0)) return 0.0;
    const double T = p / rho;
    if (CH.model == 2) return (T > CH.tign) ? CH.rate : 0.0;
    return CH.rate * std::exp(-CH.tign / T);
}

// ---------------------------------------------------------------------------
// WENO5-ZI kernel (code/active/Face_Fluxes.h::weno5_zi, absolute floor 1e-40)
// ---------------------------------------------------------------------------
namespace kern
{
    inline double zi_g(double b, double bmin, double lam)
    {
        const double eps = 1.0e-40;
        const double dm  = b - bmin;
        return dm * dm * dm / (dm * dm + lam * b * b + eps);
    }

    inline double zi_ratio(double tau, double beta)
    {
        const double den = beta + 1.0e-40;
        return (den > 0.0) ? tau / den : 0.0;
    }

    // Both face values of ONE cell from its five-cell window
    // (code/active/Face_Fluxes.h::v1_recon_cell with weno_control_mode=standard):
    //   iph = value at the cell's right face, imh = value at its left face.
    // theta_w (2026-09-17, arm A1): scale-selective dissipation of Maulik, San &
    // Behera, Comput. Fluids 174 (2018) sec.2.4, Eqs.(10)-(11).  The normalised
    // nonlinear weights are blended with the linear optimal weights,
    //     w~_k = (1 - theta_w) d_k + theta_w w_k,   theta_w = (l-l_min)/(L-l_min),
    // so the finest level keeps the full nonlinear weight and the coarsest level
    // degenerates to the linear (unlimited) fifth-order stencil.  theta_w = 1 is
    // the default and leaves every floating-point operation of the default path
    // untouched (the branch below is not taken).
    inline void weno5_zi_cell(double m2, double m1, double c0, double p1, double p2, double lam, double& iph, double& imh,
                              double theta_w = 1.0)
    {
        {   // right face of the cell: upwind-biased stencil (m2,m1,c0,p1,p2)
            const double d1 = 1.0 / 10.0, d2 = 6.0 / 10.0, d3 = 3.0 / 10.0;
            const double b1 = 13.0 / 12.0 * (m2 - 2.0 * m1 + c0) * (m2 - 2.0 * m1 + c0)
                            + 1.0 / 4.0 * (m2 - 4.0 * m1 + 3.0 * c0) * (m2 - 4.0 * m1 + 3.0 * c0);
            const double b2 = 13.0 / 12.0 * (m1 - 2.0 * c0 + p1) * (m1 - 2.0 * c0 + p1) + 1.0 / 4.0 * (m1 - p1) * (m1 - p1);
            const double b3 = 13.0 / 12.0 * (c0 - 2.0 * p1 + p2) * (c0 - 2.0 * p1 + p2)
                            + 1.0 / 4.0 * (3.0 * c0 - 4.0 * p1 + p2) * (3.0 * c0 - 4.0 * p1 + p2);
            const double bmin = std::min(std::min(b1, b2), b3);
            const double tau  = std::fabs(zi_g(b1, bmin, lam) - zi_g(b3, bmin, lam));
            const double a1 = d1 * (1.0 + zi_ratio(tau, b1));
            const double a2 = d2 * (1.0 + zi_ratio(tau, b2));
            const double a3 = d3 * (1.0 + zi_ratio(tau, b3));
            const double sw = a1 + a2 + a3;
            double w1 = a1 / sw, w2 = a2 / sw, w3 = a3 / sw;
            if (theta_w != 1.0)
            {
                w1 = (1.0 - theta_w) * d1 + theta_w * w1;
                w2 = (1.0 - theta_w) * d2 + theta_w * w2;
                w3 = (1.0 - theta_w) * d3 + theta_w * w3;
            }
            iph = w1 * (1.0 / 3.0 * m2 - 7.0 / 6.0 * m1 + 11.0 / 6.0 * c0)
                + w2 * (-1.0 / 6.0 * m1 + 5.0 / 6.0 * c0 + 1.0 / 3.0 * p1)
                + w3 * (1.0 / 3.0 * c0 + 5.0 / 6.0 * p1 - 1.0 / 6.0 * p2);
        }
        {   // left face of the cell: downwind-biased stencil (m2,m1,c0,p1,p2)
            const double d1 = 3.0 / 10.0, d2 = 6.0 / 10.0, d3 = 1.0 / 10.0;
            const double b1 = 13.0 / 12.0 * (m2 - 2.0 * m1 + c0) * (m2 - 2.0 * m1 + c0)
                            + 1.0 / 4.0 * (m2 - 4.0 * m1 + 3.0 * c0) * (m2 - 4.0 * m1 + 3.0 * c0);
            const double b2 = 13.0 / 12.0 * (m1 - 2.0 * c0 + p1) * (m1 - 2.0 * c0 + p1) + 1.0 / 4.0 * (m1 - p1) * (m1 - p1);
            const double b3 = 13.0 / 12.0 * (c0 - 2.0 * p1 + p2) * (c0 - 2.0 * p1 + p2)
                            + 1.0 / 4.0 * (3.0 * c0 - 4.0 * p1 + p2) * (3.0 * c0 - 4.0 * p1 + p2);
            const double bmin = std::min(std::min(b1, b2), b3);
            const double tau  = std::fabs(zi_g(b1, bmin, lam) - zi_g(b3, bmin, lam));
            const double a1 = d1 * (1.0 + zi_ratio(tau, b1));
            const double a2 = d2 * (1.0 + zi_ratio(tau, b2));
            const double a3 = d3 * (1.0 + zi_ratio(tau, b3));
            const double sw = a1 + a2 + a3;
            double w1 = a1 / sw, w2 = a2 / sw, w3 = a3 / sw;
            if (theta_w != 1.0)
            {
                w1 = (1.0 - theta_w) * d1 + theta_w * w1;
                w2 = (1.0 - theta_w) * d2 + theta_w * w2;
                w3 = (1.0 - theta_w) * d3 + theta_w * w3;
            }
            imh = w1 * (1.0 / 3.0 * c0 + 5.0 / 6.0 * m1 - 1.0 / 6.0 * m2)
                + w2 * (-1.0 / 6.0 * p1 + 5.0 / 6.0 * c0 + 1.0 / 3.0 * m1)
                + w3 * (1.0 / 3.0 * p2 - 7.0 / 6.0 * p1 + 11.0 / 6.0 * c0);
        }
    }

    // code/active/Face_Fluxes.h::thinc_cell_recon (absolute eps, O(1) data; the
    // characteristic fields this is applied to are O(1) after the Roe scaling)
    inline void thinc_cell_recon(double u_m1, double u_0, double u_p1, double beta, double& qiph, double& qimh)
    {
        double sc = std::max(std::max(std::fabs(u_m1), std::fabs(u_0)), std::fabs(u_p1));
        const double eps = 1.0e-20 * (sc > 0.0 ? sc : 1.0);
        const double qmin = std::min(u_m1, u_p1);
        const double qmax = std::max(u_m1, u_p1) - qmin;
        const double theta = (u_p1 > u_m1) ? 1.0 : ((u_p1 < u_m1) ? -1.0 : 0.0);
        if (theta == 0.0 || qmax < eps || (u_p1 - u_0) * (u_0 - u_m1) <= 0.0)
        {
            qiph = u_0;
            qimh = u_0;
            return;
        }
        const double C = (u_0 - qmin + eps) / (qmax + eps);
        const double B = std::exp(beta * theta * (2.0 * C - 1.0));
        const double A = (B / std::cosh(beta) - 1.0) / std::tanh(beta);
        qiph = qmin + 0.5 * qmax * (1.0 + theta * (std::tanh(beta) + A) / (1.0 + A * std::tanh(beta)));
        qimh = qmin + 0.5 * qmax * (1.0 + theta * A);
    }

    // code/active/Face_Fluxes.h::v1_characteristic_basis on (rho, rho u, Etilde)
    inline bool char_basis(const double* QL, const double* QR, double (&L)[3][3], double (&R)[3][3])
    {
        const double gam = CH.gam;
        const double rhoL = QL[0], rhoR = QR[0];
        if (!(rhoL > 0.0) || !(rhoR > 0.0)) return false;
        const double uL = QL[1] / rhoL, uR = QR[1] / rhoR;
        const double pL = (gam - 1.0) * (QL[2] - 0.5 * QL[1] * uL);
        const double pR = (gam - 1.0) * (QR[2] - 0.5 * QR[1] * uR);
        if (!(pL > 0.0) || !(pR > 0.0)) return false;
        const double hL = (QL[2] + pL) / rhoL, hR = (QR[2] + pR) / rhoR;
        const double srL = std::sqrt(rhoL), srR = std::sqrt(rhoR);
        const double inv = 1.0 / (srL + srR);
        const double u = (srL * uL + srR * uR) * inv;
        const double h = (srL * hL + srR * hR) * inv;
        const double c2 = (gam - 1.0) * (h - 0.5 * u * u);
        if (!std::isfinite(c2) || c2 <= 0.0) return false;
        const double c = std::sqrt(c2);
        const double b = (gam - 1.0) / c2;
        L[0][0] = 0.5 * (0.5 * b * u * u + u / c);
        L[0][1] = -0.5 * (b * u + 1.0 / c);
        L[0][2] = 0.5 * b;
        L[1][0] = 1.0 - 0.5 * b * u * u;
        L[1][1] = b * u;
        L[1][2] = -b;
        L[2][0] = 0.5 * (0.5 * b * u * u - u / c);
        L[2][1] = -0.5 * (b * u - 1.0 / c);
        L[2][2] = 0.5 * b;
        R[0][0] = 1.0;         R[0][1] = 1.0;           R[0][2] = 1.0;
        R[1][0] = u - c;       R[1][1] = u;             R[1][2] = u + c;
        R[2][0] = h - u * c;   R[2][1] = 0.5 * u * u;   R[2][2] = h + u * c;
        return true;
    }

    // code/active/HLLC_Solver.h::hllc_flux, N == 4, Davis wave speeds
    inline bool hllc_flux(const double* UL, const double* UR, double* flux)
    {
        const double gam = CH.gam, q0 = CH.q0;
        const double rhoL = UL[0], rhoR = UR[0];
        if (!(rhoL > 0.0) || !(rhoR > 0.0)) return false;
        for (int j = 0; j < 4; ++j) if (!std::isfinite(UL[j]) || !std::isfinite(UR[j])) return false;
        const double uL = UL[1] / rhoL, uR = UR[1] / rhoR;
        const double pL = (gam - 1.0) * (UL[2] - 0.5 * UL[1] * uL - q0 * UL[3]);
        const double pR = (gam - 1.0) * (UR[2] - 0.5 * UR[1] * uR - q0 * UR[3]);
        if (!(pL > 0.0) || !(pR > 0.0)) return false;
        const double aL = std::sqrt(gam * pL / rhoL), aR = std::sqrt(gam * pR / rhoR);
        const double sL = std::min(uR - aR, uL - aL);
        const double sR = std::max(uL + aL, uR + aR);
        double fL[4] = {UL[1], UL[1] * uL + pL, uL * (UL[2] + pL), UL[3] * uL};
        double fR[4] = {UR[1], UR[1] * uR + pR, uR * (UR[2] + pR), UR[3] * uR};
        if (sL >= 0.0) { for (int j = 0; j < 4; ++j) flux[j] = fL[j]; return true; }
        if (sR <= 0.0) { for (int j = 0; j < 4; ++j) flux[j] = fR[j]; return true; }
        const double alphaL = rhoL * (sL - uL), alphaR = rhoR * (sR - uR);
        const double alphaDen = alphaR - alphaL;
        const double denScale = std::max({1.0, std::fabs(alphaL), std::fabs(alphaR)});
        if (!std::isfinite(alphaDen) || std::fabs(alphaDen) <= std::numeric_limits<double>::epsilon() * denScale) return false;
        const double sStar = (alphaR * uR - alphaL * uL + pL - pR) / alphaDen;
        const double pStar = (alphaR * pL - alphaL * pR - alphaL * alphaR * (uL - uR)) / alphaDen;
        if (!std::isfinite(sStar) || !std::isfinite(pStar) || pStar < 0.0) return false;
        double cand[4];
        if (sStar >= 0.0)
        {
            const double starDen = sL - sStar;
            if (std::fabs(starDen) <= std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(sL), std::fabs(sStar)})) return false;
            const double rhoStar = alphaL / starDen;
            const double eStar = UL[2] / rhoL + (sStar - uL) * (sStar + pL / alphaL);
            if (!(rhoStar > 0.0) || !std::isfinite(eStar)) return false;
            cand[0] = rhoStar * sStar;
            cand[1] = rhoStar * sStar * sStar + pStar;
            cand[2] = sStar * (rhoStar * eStar + pStar);
            cand[3] = rhoStar * sStar * (UL[3] / rhoL);
        }
        else
        {
            const double starDen = sR - sStar;
            if (std::fabs(starDen) <= std::numeric_limits<double>::epsilon() * std::max({1.0, std::fabs(sR), std::fabs(sStar)})) return false;
            const double rhoStar = alphaR / starDen;
            const double eStar = UR[2] / rhoR + (sStar - uR) * (sStar + pR / alphaR);
            if (!(rhoStar > 0.0) || !std::isfinite(eStar)) return false;
            cand[0] = rhoStar * sStar;
            cand[1] = rhoStar * sStar * sStar + pStar;
            cand[2] = sStar * (rhoStar * eStar + pStar);
            cand[3] = rhoStar * sStar * (UR[3] / rhoR);
        }
        for (int j = 0; j < 4; ++j) if (!std::isfinite(cand[j])) return false;
        for (int j = 0; j < 4; ++j) flux[j] = cand[j];
        return true;
    }
} // namespace kern

// ---------------------------------------------------------------------------
// Admission criterion state: the detail budget of every cell that has a detail,
// keyed by (level, index).  Channels are kept apart because the criterion reads
// them apart (PREREG sec.2: separate rho/p/Y detail fields for the criterion,
// ONE combined threshold for the mesh).
// ---------------------------------------------------------------------------
struct EtaRec
{
    double e_rho = 0.0, e_p = 0.0, e_u = 0.0, e_Y = 0.0;
    double eta   = 0.0;   // tree budget eta = max over the channels the tree reads
};

// ---------------------------------------------------------------------------
// Tree caliber (2026-09-15).  --tree-caliber frozen reproduces the thresholding
// of the manuscript's frozen code, code/candidate/Wavelet.h:
//   detail      5-point prediction of the CONSERVED state from the parent level,
//               xi1 = -22/128, xi2 = 3/128 (Wavelet.h:496-512), normalized on the
//               physical primitives (mr_detail_mode=physical_primitive,
//               mr_u_norm=legacy, mr_include_y=direct, relative floors 1e-8;
//               Wavelet.h:560-612)
//   refinement  eta >= eps_l with eps_l = eps*2^(l-Lmax) floored at 1e-14
//               (Wavelet.h:531 + hartens_predictive_thresholding's ratio>=1)
//   safety zone eta >= 2^(2*p_w)*eps_l keeps the GRANDCHILDREN too
//               (Wavelet.h:1041; mr_p_w=1.5 -> ratio 8, the production value)
//   neighbours  a triggered cell also keeps the adjacent child of each same-level
//               neighbour (Wavelet.h:1033-1039)
// --tree-caliber samurai keeps the library's own criterion (4*eps_l because
// harten() passes regularity+dim into mr_criteria_op, relative_detail(true),
// no safety zone) so every pre-2026-09-15 number stays reproducible.
struct TreeParams
{
    bool        frozen    = true;
    double      pw        = 1.5;    // safety-zone exponent, ratio = 2^(2*pw)
    int         pred      = 5;      // 5 = frozen 5-point prediction, 3 = samurai's
    bool        nbr       = true;   // keep the neighbours' adjacent children
    bool        incl_Y    = true;   // mr_include_y = direct
    double      eps       = 2e-3;
    std::size_t max_level = 9;
    double eps_l(std::size_t l) const
    {
        return std::max(eps * std::pow(2.0, static_cast<double>(l) - static_cast<double>(max_level)), 1.0e-14);
    }
};

// per-level census of the detail field: how many cells carry eta >= eta_c on
// each level (summed over steps) and the largest eta seen there.  The frozen
// code's own field on the uniform level-9 grid has 8 / 10 / 10 cells above
// eta_c on levels 9 / 8 / 7 and maxima 8.1e-1 / 6.3e-1 / 2.6e-1; the
// cross-scale re-open branch draws its ancestors from levels L-1 and L-2, so
// this is the field that decides whether it can fire at all.
struct EtaCensus
{
    std::vector<long long> n_above;
    std::vector<long long> n_cells;
    std::vector<double>    eta_max;
};

struct TreeCounters
{
    long long adapt_iters = 0, regrids = 0, calls = 0, fixed_point = 0;
    long long refine_tags = 0, coarsen_tags = 0, undecidable = 0;
    long long last_refine = 0, last_coarsen = 0, sweep_refine = 0, sweep_coarsen = 0;
    long long proj_single = 0, coarse_sub = 0;
    std::vector<long long> sweep_hist;
    long long pred3_fallback = 0, no_stencil = 0, no_parent = 0, bad_state = 0;
    long long detail_cells = 0;
};

struct GateParams
{
    double eta_c   = 0.01;
    double alpha_c = 2.3;
    int    k_max   = 2;
    double c_th    = 0.30;
    double cY_th   = 0.30;
    double delta   = 1.0e-14;
    bool   use_Y   = false;   // arm present_y / present_y_ctrl: Y enters the criterion
    bool   eta_Y   = false;   // frozen caliber: e_Y enters the AMPLITUDE budget only
                              // (Config.h:720 mr_include_y=direct, w_y=1), with the
                              // THINC field set, the cross-scale form and the shape
                              // layer left exactly as in the `present` arm
    bool   ctrl    = false;   // arm present_y_ctrl: beta driven by the cross-level ratio
    double beta0   = 1.6;
    double beta_max = 2.4;
    bool   ungated = false;   // arm ungated: no criterion at all
    bool   off     = false;   // arm weno: no THINC at all
};

using EtaMap = std::unordered_map<long long, EtaRec>;

struct GateData
{
    std::vector<EtaMap> lvl;   // indexed by level
    const EtaRec* get(std::size_t level, long long i) const
    {
        if (level >= lvl.size()) return nullptr;
        auto it = lvl[level].find(i);
        return (it == lvl[level].end()) ? nullptr : &it->second;
    }
};

// envelope (half-width 1) of one channel around (level,i); returns false when
// the centre cell itself has no detail (the legacy "gate_reject_link" branch)
static bool envelope(const GateData& gd, std::size_t level, long long i, int channel, double& out)
{
    const EtaRec* c = gd.get(level, i);
    if (!c) return false;
    auto pick = [&](const EtaRec& r) -> double
    {
        switch (channel)
        {
            case 0: return r.e_rho;
            case 1: return r.e_p;
            case 2: return r.e_u;
            case 3: return r.e_Y;
            default: return 0.0;
        }
    };
    out = pick(*c);
    for (int d = -1; d <= 1; d += 2)
    {
        const EtaRec* n = gd.get(level, i + d);
        if (n) out = std::max(out, pick(*n));
    }
    return true;
}

static bool envelope_budget(const GateData& gd, std::size_t level, long long i, bool use_Y, double& out)
{
    const EtaRec* c = gd.get(level, i);
    if (!c) return false;
    auto pick = [&](const EtaRec& r) { return std::max(std::max(r.e_rho, r.e_p), use_Y ? std::max(r.e_u, r.e_Y) : r.e_u); };
    (void)0;
    out = pick(*c);
    for (int d = -1; d <= 1; d += 2)
    {
        const EtaRec* n = gd.get(level, i + d);
        if (n) out = std::max(out, pick(*n));
    }
    return true;
}

struct GateCounters
{
    long long evaluated = 0, admitted = 0, no_detail = 0, amp_reject = 0, shape_reject = 0;
    long long xs_pass = 0, amp_pass = 0, selected = 0;
    // frozen-semantics layer counters (main.cpp prints the same names):
    //   xs_evals  = faces that FAILED the amplitude test and tried the re-open
    //   xs_rescue = of those, the ones the re-open branch let through
    //   xs_rej_floor/ratio = per-k rejections at condition (a)/(b)
    //   nonmono/contact     = the two halves of the shape layer
    long long xs_evals = 0, xs_rescue = 0, xs_rej_floor = 0, xs_rej_ratio = 0, xs_nochain = 0;
    long long nonmono_rej = 0, contact_rej = 0;
    double beta_sum = 0.0, beta_max_seen = 0.0;
    long long beta_n = 0;
    long long ctrl_dbeta_nonzero = 0;
    double ctrl_dbeta_max = 0.0;
};

// Criterion of sec3_scheme_zh.tex Eq.(gatebox).  Returns true when THINC may
// enter the BVD comparison on this face side; beta_out carries the controller's
// value (PREREG sec.4) when the controller arm is on.
static bool admit_thinc(const GateData& gd, const GateParams& gp, std::size_t level, long long idx,
                        double rho_m1, double rho_0, double rho_p1,
                        double Y_m1, double Y_0, double Y_p1,
                        GateCounters& ct, double& beta_out)
{
    beta_out = gp.beta0;
    if (gp.off) return false;
    ct.evaluated++;
    if (gp.ungated) { ct.admitted++; return true; }

    double eta0 = 0.0;
    if (!envelope_budget(gd, level, idx, gp.use_Y || gp.eta_Y, eta0)) { ct.no_detail++; return false; }

    const bool G_amp = (eta0 >= gp.eta_c);
    bool G_xs = false;
    double s_hat = std::numeric_limits<double>::infinity();
    if (!G_amp) ct.xs_evals++;
    for (int k = 1; k <= gp.k_max; ++k)
    {
        if (static_cast<long long>(level) - k < 0) break;
        const std::size_t la = level - static_cast<std::size_t>(k);
        const long long ia = idx >> k;
        double etak = 0.0;
        if (!envelope_budget(gd, la, ia, gp.use_Y || gp.eta_Y, etak)) { if (!G_amp) ct.xs_nochain++; continue; }
        if (etak < gp.eta_c) { if (!G_amp) ct.xs_rej_floor++; continue; }
        const double bound = std::pow(2.0, static_cast<double>(k) * gp.alpha_c) * (eta0 + gp.delta);
        bool pass = (etak + gp.delta <= bound);
        double s_k = std::log2((etak + gp.delta) / (eta0 + gp.delta)) / static_cast<double>(k);
        if (gp.use_Y)
        {
            // PREREG sec.3: min(s_rho, s_Y) <= alpha_c -- either channel irregular lets the face through
            double r0 = 0.0, rk = 0.0, y0 = 0.0, yk = 0.0;
            const bool okr = envelope(gd, level, idx, 0, r0) && envelope(gd, la, ia, 0, rk);
            const bool oky = envelope(gd, level, idx, 3, y0) && envelope(gd, la, ia, 3, yk);
            double s_rho = std::numeric_limits<double>::infinity(), s_Y = std::numeric_limits<double>::infinity();
            if (okr) s_rho = std::log2((rk + gp.delta) / (r0 + gp.delta)) / static_cast<double>(k);
            if (oky) s_Y = std::log2((yk + gp.delta) / (y0 + gp.delta)) / static_cast<double>(k);
            s_k = std::min(s_rho, s_Y);
            pass = (s_k <= gp.alpha_c);
        }
        if (pass) { G_xs = true; s_hat = s_k; break; }
        if (!G_amp) ct.xs_rej_ratio++;
    }
    if (!G_amp && G_xs) ct.xs_rescue++;
    if (G_amp) ct.amp_pass++;
    if (G_xs) ct.xs_pass++;
    if (!(G_amp || G_xs)) { ct.amp_reject++; return false; }

    const EtaRec* c = gd.get(level, idx);
    if (!c) { ct.no_detail++; return false; }
    const bool mono_rho = ((rho_p1 - rho_0) * (rho_0 - rho_m1) > 0.0);
    const bool ratio_rho = (c->e_rho + c->e_p > 0.0) && ((1.0 - gp.c_th) * c->e_rho >= gp.c_th * c->e_p);
    if (!mono_rho) ct.nonmono_rej++;
    else if (!ratio_rho) ct.contact_rej++;
    bool G_sh = mono_rho && ratio_rho;
    if (!G_sh && gp.use_Y)
    {
        const bool mono_Y = ((Y_p1 - Y_0) * (Y_0 - Y_m1) > 0.0);
        const bool ratio_Y = (c->e_Y + c->e_p > 0.0) && ((1.0 - gp.cY_th) * c->e_Y >= gp.cY_th * c->e_p);
        G_sh = mono_Y && ratio_Y;
    }
    if (!G_sh) { ct.shape_reject++; return false; }

    if (gp.ctrl)
    {
        double s = std::isfinite(s_hat) ? s_hat : 0.0;
        if (s < 0.0) s = 0.0;
        const double f = std::min(1.0, s / gp.alpha_c);
        beta_out = gp.beta0 + (gp.beta_max - gp.beta0) * f;
        const double db = beta_out - gp.beta0;
        if (db != 0.0) ct.ctrl_dbeta_nonzero++;
        ct.ctrl_dbeta_max = std::max(ct.ctrl_dbeta_max, db);
    }
    ct.beta_sum += beta_out;
    ct.beta_max_seen = std::max(ct.beta_max_seen, beta_out);
    ct.beta_n++;
    ct.admitted++;
    return true;
}

// ---------------------------------------------------------------------------
// Level-dependent linearisation of the WENO weights (arm A1 = "maulik",
// Maulik, San & Behera, Comput. Fluids 174 (2018) sec.2.4, Eqs.(10)-(11)).
// This is the ONLY difference between arm `maulik` and arm `weno`: same base
// scheme, same Riemann solver, same time integration, same tree caliber, same
// reaction step, THINC/BVD off in both.  Off by default, and when off every
// reconstruction is called with theta_w = 1, i.e. bit-for-bit the old path.
// ---------------------------------------------------------------------------
struct LevelLin
{
    bool        on       = false;
    std::size_t min_level = 0;
    std::size_t max_level = 0;

    double theta(std::size_t l) const
    {
        if (!on || max_level <= min_level) return 1.0;
        if (l <= min_level) return 0.0;
        if (l >= max_level) return 1.0;
        return static_cast<double>(l - min_level) / static_cast<double>(max_level - min_level);
    }
};

// coverage census of theta_w: the smallest/largest theta_w actually used, the
// number of cell reconstructions carried out with theta_w < 1, and, per level,
// how many leaf cells were visited (summed over all RK stages of all steps).
struct ThetaCensus
{
    double    theta_min = 2.0;
    double    theta_max = -1.0;
    long long cells_lin = 0;   // leaf cells reconstructed with theta_w < 1
    long long cells_all = 0;
    std::vector<long long> cells_per_level;
};

// Reaction-step integrator (2026-09-17 control arm).  The production path is
// the Strang half step with the temperature frozen and Y integrated EXACTLY,
// Y <- Y exp(-K dt).  `euler` replaces that single expression by an explicit
// Euler step, Y <- Y - K Y h, optionally sub-cycled; nothing else in the code
// changes, so the comparison isolates the source-term integration alone.
//   nsub  > 0 : that many equal explicit sub-steps
//   nsub == 0 : per-cell sub-cycling to keep K h <= 0.5 (stability bounded)
// Off by default, and when off the production expression is reached unchanged.
// ---------------------------------------------------------------------------
struct ReactParams
{
    bool      euler = false;
    int       nsub  = 1;
    long long sub_max = 0, sub_n = 0, sub_sum = 0;
    double    kdt_max = 0.0;
};

// ---------------------------------------------------------------------------
// Stencil footprint bookkeeping (M3 hard check, pitfall 12)
// ---------------------------------------------------------------------------
struct stencil_report
{
    std::size_t intervals = 0, short_left = 0, short_right = 0;
    int worst_missing = 0;
    long long hllc_fallback = 0, char_fallback = 0;
};

// ---------------------------------------------------------------------------
// Right-hand side.  Faces are evaluated per level on the ghost values filled by
// update_ghost_mr; the WENO+THINC footprint is four cells on each side of a
// face, so max_stencil_radius(4).
// ---------------------------------------------------------------------------
template <class Field>
void compute_rhs(const Field& u, Field& rhs, const GateData& gd, const GateParams& gp, double lam,
                 stencil_report& rep, GateCounters& ct, double& flux_left_out, double& flux_right_out,
                 double* bflux_left, double* bflux_right, double xmin, double xmax,
                 const LevelLin& ll, ThetaCensus& thc, bool periodic = false)
{
    using mesh_t    = typename Field::mesh_t;
    using mesh_id_t = typename mesh_t::mesh_id_t;
    using interval_t = typename mesh_t::interval_t;
    constexpr int RL = 4, RR = 4;

    const auto& mesh = u.mesh();
    const double* ud = u.data();
    double* rd       = rhs.data();
    (void)flux_left_out; (void)flux_right_out;

    std::vector<double> fbuf;

    // Unique face at a coarse/fine interface: samurai evaluates fluxes level by
    // level, so the shared face of a coarse leaf and its finer neighbour is
    // computed twice, on predicted and on projected ghosts, and the two values
    // differ -- global conservation is lost.  The legacy code's
    // reconstruction_path=unique_face rule is reproduced here: the value
    // computed on the FINE side is the one both sides use.  Only the two end
    // faces of every same-level interval can sit on a jump, so recording those
    // is enough.
    struct EndFace
    {
        std::size_t level;
        long long idx;
        std::size_t cell_flat;
        int side;      // 0 = left end of the interval, 1 = right end
        double f[NC];
    };
    std::vector<EndFace> ends;

    samurai::for_each_interval(
        mesh[mesh_id_t::cells],
        [&](std::size_t level, const auto& i, const auto&)
        {
            const auto n    = static_cast<std::size_t>(i.size());
            const double dx = mesh.cell_length(level);

            // arm A1: theta_w is a property of the level the reconstruction is
            // carried out on, so it is constant over a same-level interval.
            const double theta_w = ll.theta(level);
            if (thc.cells_per_level.size() <= level) thc.cells_per_level.resize(level + 1, 0);
            thc.cells_per_level[level] += static_cast<long long>(n);
            thc.cells_all += static_cast<long long>(n);
            if (theta_w < 1.0) thc.cells_lin += static_cast<long long>(n);
            thc.theta_min = std::min(thc.theta_min, theta_w);
            thc.theta_max = std::max(thc.theta_max, theta_w);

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
            fbuf.resize((n + 1) * NC);

            for (std::size_t kk = 0; kk <= n; ++kk)
            {
                // face at the left side of cell (i.start + kk):
                // window w[0..7] with w[3] = cell left of the face, w[4] = right
                const long long cell_r = static_cast<long long>(i.start) + static_cast<long long>(kk);
                double Q[8][NC];
                for (int m = 0; m < 8; ++m)
                {
                    const long long fl = base + cell_r - 4 + m;
                    for (std::size_t c = 0; c < NC; ++c) Q[m][c] = ud[static_cast<std::size_t>(fl) * NC + c];
                }

                double f[NC];
                double UL[NC], UR[NC];
                bool ok = false;

                // ---- characteristic projection on (rho, rho u, Etilde) + Y ----
                double Lm[3][3], Rm[3][3];
                double Qt3[3] = {Q[3][0], Q[3][1], Q[3][2] - CH.q0 * Q[3][3]};
                double Qt4[3] = {Q[4][0], Q[4][1], Q[4][2] - CH.q0 * Q[4][3]};
                if (kern::char_basis(Qt3, Qt4, Lm, Rm))
                {
                    double C[8][NC];
                    bool posrho = true;
                    for (int m = 0; m < 8; ++m) if (!(Q[m][0] > 0.0)) posrho = false;
                    if (posrho)
                    {
                        for (int m = 0; m < 8; ++m)
                        {
                            const double qt[3] = {Q[m][0], Q[m][1], Q[m][2] - CH.q0 * Q[m][3]};
                            for (int a = 0; a < 3; ++a)
                            {
                                C[m][a] = 0.0;
                                for (int b = 0; b < 3; ++b) C[m][a] += Lm[a][b] * qt[b];
                            }
                            C[m][3] = Q[m][3] / Q[m][0]; // lambda = u Riemann invariant Y
                        }
                        double CL_face[NC], CR_face[NC], tmp_iph[NC], tmp_imh[NC];
                        // baseline polynomial face states (cells 3 and 4)
                        for (std::size_t c = 0; c < NC; ++c)
                        {
                            double a1, a2;
                            kern::weno5_zi_cell(C[1][c], C[2][c], C[3][c], C[4][c], C[5][c], lam, a1, a2, theta_w);
                            CL_face[c] = a1;
                            kern::weno5_zi_cell(C[2][c], C[3][c], C[4][c], C[5][c], C[6][c], lam, tmp_iph[c], tmp_imh[c], theta_w);
                            CR_face[c] = tmp_imh[c];
                            (void)a2;
                        }
                        // ---- THINC / BVD, one side at a time ----
                        if (!gp.off)
                        {
                            for (int side = 0; side < 2; ++side)
                            {
                                const int k = 3 + side;
                                // deciding cell = w[k]: index (cell_r - 1 + side) at this level
                                const long long didx = cell_r - 1 + side;
                                double beta_sel = gp.beta0;
                                const double rho_m1 = Q[k - 1][0], rho_0 = Q[k][0], rho_p1 = Q[k + 1][0];
                                const double Y_m1 = Q[k - 1][3] / std::max(Q[k - 1][0], 1e-300);
                                const double Y_0  = Q[k][3] / std::max(Q[k][0], 1e-300);
                                const double Y_p1 = Q[k + 1][3] / std::max(Q[k + 1][0], 1e-300);
                                if (!admit_thinc(gd, gp, level, didx, rho_m1, rho_0, rho_p1, Y_m1, Y_0, Y_p1, ct, beta_sel)) continue;

                                // fields sharpened: entropy characteristic (1) always,
                                // species (3) as well on the Y arms so that rho and rho*Y
                                // carry the same jump position and beta (PREREG sec.3)
                                int fields[2];
                                int nf = 0;
                                fields[nf++] = 1;
                                if (gp.use_Y) fields[nf++] = 3;
                                bool any = false;
                                for (int fi = 0; fi < nf; ++fi)
                                {
                                    const int E = fields[fi];
                                    double Wm_iph, Wm_imh, Wk_iph, Wk_imh, Wp_iph, Wp_imh;
                                    kern::weno5_zi_cell(C[k - 3][E], C[k - 2][E], C[k - 1][E], C[k][E], C[k + 1][E], lam, Wm_iph, Wm_imh, theta_w);
                                    kern::weno5_zi_cell(C[k - 2][E], C[k - 1][E], C[k][E], C[k + 1][E], C[k + 2][E], lam, Wk_iph, Wk_imh, theta_w);
                                    kern::weno5_zi_cell(C[k - 1][E], C[k][E], C[k + 1][E], C[k + 2][E], C[k + 3][E], lam, Wp_iph, Wp_imh, theta_w);
                                    double Tm_iph, Tm_imh, Tk_iph, Tk_imh, Tp_iph, Tp_imh;
                                    kern::thinc_cell_recon(C[k - 2][E], C[k - 1][E], C[k][E], beta_sel, Tm_iph, Tm_imh);
                                    kern::thinc_cell_recon(C[k - 1][E], C[k][E], C[k + 1][E], beta_sel, Tk_iph, Tk_imh);
                                    kern::thinc_cell_recon(C[k][E], C[k + 1][E], C[k + 2][E], beta_sel, Tp_iph, Tp_imh);
                                    const double tbv_w = std::fabs(Wm_iph - Wk_imh) + std::fabs(Wk_iph - Wp_imh);
                                    const double tbv_t = std::fabs(Tm_iph - Tk_imh) + std::fabs(Tk_iph - Tp_imh);
                                    if (!(tbv_t < tbv_w)) continue;
                                    const double v = (side == 0) ? Tk_iph : Tk_imh;
                                    if (!std::isfinite(v)) continue;
                                    if (side == 0) CL_face[E] = v; else CR_face[E] = v;
                                    any = true;
                                }
                                if (any) ct.selected++;
                            }
                        }
                        // ---- back transform ----
                        for (int a = 0; a < 3; ++a)
                        {
                            UL[a] = 0.0; UR[a] = 0.0;
                            for (int b = 0; b < 3; ++b) { UL[a] += Rm[a][b] * CL_face[b]; UR[a] += Rm[a][b] * CR_face[b]; }
                        }
                        UL[3] = UL[0] * CL_face[3];
                        UR[3] = UR[0] * CR_face[3];
                        UL[2] += CH.q0 * UL[3];
                        UR[2] += CH.q0 * UR[3];
                        ok = (UL[0] > 0.0) && (UR[0] > 0.0) && (pressure_of(UL) > 0.0) && (pressure_of(UR) > 0.0);
                        for (int a = 0; a < 4; ++a) if (!std::isfinite(UL[a]) || !std::isfinite(UR[a])) ok = false;
                    }
                }
                if (!ok)
                {
                    rep.char_fallback++;
                    for (std::size_t c = 0; c < NC; ++c) { UL[c] = Q[3][c]; UR[c] = Q[4][c]; }
                }
                if (!kern::hllc_flux(UL, UR, f))
                {
                    rep.hllc_fallback++;
                    // Rusanov fallback (legacy v1_riemann_flux)
                    const double rl = UL[0] > 0 ? UL[0] : 1e-300, rr = UR[0] > 0 ? UR[0] : 1e-300;
                    const double ul = UL[1] / rl, ur = UR[1] / rr;
                    const double pl = std::max(pressure_of(UL), 1e-300), pr = std::max(pressure_of(UR), 1e-300);
                    const double s = std::max(std::fabs(ul) + std::sqrt(CH.gam * pl / rl), std::fabs(ur) + std::sqrt(CH.gam * pr / rr));
                    double fl[4] = {UL[1], UL[1] * ul + pl, ul * (UL[2] + pl), UL[3] * ul};
                    double fr[4] = {UR[1], UR[1] * ur + pr, ur * (UR[2] + pr), UR[3] * ur};
                    for (int c = 0; c < 4; ++c) f[c] = 0.5 * (fl[c] + fr[c]) - 0.5 * s * (UR[c] - UL[c]);
                }
                for (std::size_t c = 0; c < NC; ++c) fbuf[kk * NC + c] = f[c];

                // boundary flux bookkeeping.  A periodic domain has no boundary
                // face: x = xmin and x = xmax are the SAME face (and on a
                // two-level grid they sit on different levels), so recording
                // them would inject a spurious flux into the balance.
                if (!periodic)
                {
                    const double xface = xmin + (xmax - xmin) * static_cast<double>(cell_r) * dx;
                    if (kk == 0 && std::fabs(xface - xmin) < 0.25 * dx)
                        for (std::size_t c = 0; c < NC; ++c) bflux_left[c] = f[c];
                    if (kk == n && std::fabs(xface - xmax) < 0.25 * dx)
                        for (std::size_t c = 0; c < NC; ++c) bflux_right[c] = f[c];
                }
            }

            for (std::size_t kk = 0; kk < n; ++kk)
            {
                const std::size_t fl = static_cast<std::size_t>(base + static_cast<long long>(i.start) + static_cast<long long>(kk));
                for (std::size_t c = 0; c < NC; ++c)
                    rd[fl * NC + c] = -(fbuf[(kk + 1) * NC + c] - fbuf[kk * NC + c]) / dx;
            }

            {
                EndFace el;
                el.level = level; el.idx = i.start; el.side = 0;
                el.cell_flat = static_cast<std::size_t>(base + static_cast<long long>(i.start));
                for (std::size_t c = 0; c < NC; ++c) el.f[c] = fbuf[c];
                ends.push_back(el);
                EndFace er;
                er.level = level; er.idx = i.end; er.side = 1;
                er.cell_flat = static_cast<std::size_t>(base + static_cast<long long>(i.end) - 1);
                for (std::size_t c = 0; c < NC; ++c) er.f[c] = fbuf[n * NC + c];
                ends.push_back(er);
            }
        });

    if (!ends.empty())
    {
        auto key = [&](std::size_t l, long long i)
        {
            if (periodic)
            {
                const long long N = static_cast<long long>(1) << l;
                i %= N;
                if (i < 0) i += N;
            }
            return (static_cast<long long>(l) << 45) + i;
        };
        std::unordered_map<long long, std::size_t> loc;
        loc.reserve(ends.size() * 2);
        for (std::size_t k = 0; k < ends.size(); ++k) loc[key(ends[k].level, ends[k].idx)] = k;
        for (const auto& e : ends)
        {
            auto it = loc.find(key(e.level + 1, 2 * e.idx));
            if (it == loc.end()) continue;
            const EndFace& fine = ends[it->second];
            const double dxl = mesh.cell_length(e.level);
            const double sgn = (e.side == 0) ? 1.0 : -1.0;
            for (std::size_t c = 0; c < NC; ++c) rd[e.cell_flat * NC + c] += sgn * (fine.f[c] - e.f[c]) / dxl;
        }
    }
}

// ---------------------------------------------------------------------------
// Case table.  Every number is copied from the frozen code / the source papers
// named above each block; the coordinates are the folded ones.
// ---------------------------------------------------------------------------
struct CaseDef
{
    std::string name;
    double gam, q0, tign, rate; // rate already folded by L_dom
    int model;                  // 1 Arrhenius, 2 Heaviside
    double x0, t_end;
    double rhoL, uL, pL, YL;
    double rhoR, uR, pR, YR;
    double front_exact;         // folded; NaN when there is no analytic anchor
    double L_dom, x_min_phys;   // for reporting in physical units
    double plateau_lo, plateau_hi;
    double p_cj;
    bool periodic;              // true only for the accuracy case
    bool sine;                  // true: initial data is the isentropic density wave
};

// Wang-Shu-Yee-Sjogreen JCP 231 (2012) Eqs.(59)-(62) closed-form CJ burnt state
// (code/active/Init_Domain.h::d_cj_closed_form)
static void cj_closed_form(double gam, double q0, double rho_u, double u_u, double p_u,
                           double& rho_b, double& u_b, double& p_b)
{
    const double bb = -p_u - rho_u * q0 * (gam - 1.0);
    const double cc = p_u * p_u + 2.0 * (gam - 1.0) * p_u * rho_u * q0 / (gam + 1.0);
    p_b = -bb + std::sqrt(bb * bb - cc);
    rho_b = rho_u * (p_b * (gam + 1.0) - p_u) / (gam * p_b);
    const double S = (rho_u * u_u + std::sqrt(gam * p_b * rho_b)) / rho_u;
    u_b = S - std::sqrt(gam * p_b / rho_b);
}

static CaseDef make_case(const std::string& name)
{
    CaseDef c{};
    c.name = name;
    c.plateau_lo = 0.0; c.plateau_hi = -1.0;
    c.periodic = false; c.sine = false;
    if (name == "d1_cj_arrhenius")
    {
        // Source: code/active/configs/detonation_d1.cfg + Init_Domain.h problem 21
        // (Hou & Zhao IJCFD 35(4) 2021 Ex4.4 / Deng et al. AIAA J 56(10) 2018 III.A).
        // Physical: gamma=1.4, q0=25, T_ign=25, K0=16418, [0,30], x=10, t_end=1.5.
        // Folded (L_dom=30): x0=1/3, t_end=0.05, rate=16418*30=492540,
        // analytic front 20.687/30 = 0.6895667, D_CJ = 7.124703.
        c.gam = 1.4; c.q0 = 25.0; c.tign = 25.0; c.rate = 492540.0; c.model = 1;
        c.x0 = 1.0 / 3.0; c.t_end = 0.05;
        cj_closed_form(c.gam, c.q0, 1.0, 0.0, 1.0, c.rhoL, c.uL, c.pL);
        c.YL = 0.0;
        c.rhoR = 1.0; c.uR = 0.0; c.pR = 1.0; c.YR = 1.0;
        c.front_exact = 0.6895667;
        c.L_dom = 30.0; c.x_min_phys = 0.0;
        c.p_cj = c.pL;
    }
    else if (name == "c1_deng_caf171_stiff_cj")
    {
        // Source: Deng, Xie, Loubere, Shimizu & Xiao, Comput. Fluids 171 (2018)
        // sec.3.4 == Deng et al. AIAA J 56(10) 2018 sec.III.B, transcribed in
        // code/active/Init_Domain.h problem 22 and in
        // paper/restart_2026-09-04/sec5_results_zh.tex (CGS units):
        // gamma=1.4, q0=0.5196e10, T_ign=0.1155e10, 1/xi=0.5825e10 (Heaviside),
        // [0,0.05], discontinuity x=0.005, unburnt (1.201e-3,0,8.321e5,1),
        // burnt = CJ state, t_end=3e-7, analytic front x=0.03764.
        // Folded (L_dom=0.05): x0=0.1, t_end=6.0e-6, rate=5.825e9*0.05=2.9125e8,
        // front 0.7528.  Transmissive boundaries.
        c.gam = 1.4; c.q0 = 5.196e9; c.tign = 1.155e9; c.rate = 2.9125e8; c.model = 2;
        c.x0 = 0.1; c.t_end = 6.0e-6;
        cj_closed_form(c.gam, c.q0, 1.201e-3, 0.0, 8.321e5, c.rhoL, c.uL, c.pL);
        c.YL = 0.0;
        c.rhoR = 1.201e-3; c.uR = 0.0; c.pR = 8.321e5; c.YR = 1.0;
        c.front_exact = 0.7528;
        c.L_dom = 0.05; c.x_min_phys = 0.0;
        c.plateau_lo = 1.3e-3; c.plateau_hi = 1.7e-3;
        c.p_cj = c.pL;
    }
    else if (name == "c2_deng_aiaa_overdriven")
    {
        // Source: Deng, Xie, Teng & Xiao, AIAA J 56(10) 2018 sec.III.C (initial
        // data from Bao & Jin, JCP 163(1):216 (2000)), transcribed in
        // code/active/Init_Domain.h problem 26.  Chemistry, units and the right
        // state are identical to c1; only the left pressure is raised to
        // p_l = 8.27e6 (overdrive p_l/p_CJ = 1.319), t_end = 2e-7.
        // Folded: x0=0.1, t_end=4.0e-6, rate=2.9125e8.  NO analytic front.
        c.gam = 1.4; c.q0 = 5.196e9; c.tign = 1.155e9; c.rate = 2.9125e8; c.model = 2;
        c.x0 = 0.1; c.t_end = 4.0e-6;
        cj_closed_form(c.gam, c.q0, 1.201e-3, 0.0, 8.321e5, c.rhoL, c.uL, c.pL);
        c.p_cj = c.pL;
        c.pL = 8.27e6; c.YL = 0.0;
        c.rhoR = 1.201e-3; c.uR = 0.0; c.pR = 8.321e5; c.YR = 1.0;
        c.front_exact = std::numeric_limits<double>::quiet_NaN();
        c.L_dom = 0.05; c.x_min_phys = 0.0;
        c.plateau_lo = 1.3e-3; c.plateau_hi = 1.7e-3;
    }
    else if (name == "accuracy_sine")
    {
        // Isentropic density wave of PREREG_gks_vs_solform_crosslevel_2026-09-19
        // sec.1, the common problem of the cross-level judgement:
        //   rho = 1 + 0.2 sin(pi x), u = 1, p = 1 on x in [0,2], periodic, t = 2.
        // NO chemistry (model 0 => rate 0, the Strang half steps return at once,
        // Y == 0 everywhere).  Folded by L_dom = 2 as every other case here, so
        // the mesh lives on x' in [0,1] and t' = t/2 = 1; rho, u, p are
        // invariant under that folding and the wave speed stays 1, which is what
        // makes the folded grid identical to the [0,2] grid of the HGKS arm.
        // The exact solution at t = 2 is the initial datum (one full period).
        c.gam = 1.4; c.q0 = 0.0; c.tign = 0.0; c.rate = 0.0; c.model = 0;
        c.x0 = 0.0; c.t_end = 1.0;
        c.rhoL = 1.0; c.uL = 1.0; c.pL = 1.0; c.YL = 0.0;
        c.rhoR = 1.0; c.uR = 1.0; c.pR = 1.0; c.YR = 0.0;
        c.front_exact = std::numeric_limits<double>::quiet_NaN();
        c.L_dom = 2.0; c.x_min_phys = 0.0;
        c.p_cj = 1.0;
        c.periodic = true;
        c.sine = true;
    }
    else if (name == "sod" || name == "lax")
    {
        // Riemann problems of PREREG_gks_vs_solform_crosslevel_2026-09-19 sec.7.1
        // (the "discontinuity crosses a level jump" judgement).  Same states,
        // same domain [0,1], same discontinuity x0 = 0.5 and same end times as
        // hgks_1d_samurai.cpp::make_case, so the two arms solve the identical
        // problem.  NO chemistry (model 0 => rate 0, the Strang half steps
        // return at once, Y == 0 everywhere), gamma = 1.4, q0 = 0.
        // L_dom = 1 here, so folded coordinates ARE the physical ones.
        c.gam = 1.4; c.q0 = 0.0; c.tign = 0.0; c.rate = 0.0; c.model = 0;
        c.x0 = 0.5;
        if (name == "lax")
        {
            // Lax: (0.445, 0.698, 3.528) | (0.5, 0.0, 0.571), t = 0.14
            c.rhoL = 0.445; c.uL = 0.698; c.pL = 3.528; c.YL = 0.0;
            c.rhoR = 0.5;   c.uR = 0.0;   c.pR = 0.571; c.YR = 0.0;
            c.t_end = 0.14;
        }
        else
        {
            // Sod: (1, 0, 1) | (0.125, 0, 0.1), t = 0.2
            c.rhoL = 1.0;   c.uL = 0.0;   c.pL = 1.0;   c.YL = 0.0;
            c.rhoR = 0.125; c.uR = 0.0;   c.pR = 0.1;   c.YR = 0.0;
            c.t_end = 0.2;
        }
        c.front_exact = std::numeric_limits<double>::quiet_NaN();
        c.L_dom = 1.0; c.x_min_phys = 0.0;
        c.p_cj = c.pL;
        c.periodic = false;
        c.sine = false;
    }
    else
    {
        throw std::runtime_error("unknown case " + name);
    }
    return c;
}

// Exact cell average of rho = 1 + 0.2 sin(pi x) over the FOLDED cell
// [a', a'+h'] (physical x = 2 x'), i.e. of 1 + 0.2 sin(2 pi x').
static double sine_cell_average(double a, double h)
{
    const double two_pi = 6.2831853071795864769;
    return 1.0 - 0.2 / two_pi / h * (std::cos(two_pi * (a + h)) - std::cos(two_pi * a));
}

static void prim_to_cons(double rho, double u, double p, double Y, double gam, double q0, double* q)
{
    q[0] = rho;
    q[1] = rho * u;
    q[2] = p / (gam - 1.0) + 0.5 * rho * u * u + q0 * rho * Y;
    q[3] = rho * Y;
}

// ---------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("1D reacting Euler, WENO5-ZI + HLLC + THINC admission criterion on samurai", argc, argv);

    constexpr std::size_t dim = 1;
    std::string case_name = "c1_deng_caf171_stiff_cj", arm = "present";
    std::string metrics = "", dump_csv = "", ref_csv = "", h5_prefix = "";
    std::size_t min_level = 2, max_level = 9;
    double eps = 2e-3, regularity = 1.0, lam = 4.0, cfl = 0.5;
    double beta_thinc = 1.6, eta_c = 0.01, alpha_c = 2.3, c_th = 0.30, cY_th = 0.30;
    int k_max = 2;
    int uniform = 0;
    int static_two_level = 0;
    double x_split_in = -1.0;
    double tend_override = -1.0;
    std::string tree_caliber = "frozen";
    std::string react_step = "exact";      // exact | euler (2026-09-17 control arm)
    int react_substeps = 1;                // >0 fixed count, 0 = auto (K h <= 0.5)
    double mr_pw = 1.5;
    int tree_pred = 5, tree_nbr = 1, tree_incl_y = 1;
    int gate_eta_y = 0, grad_width = 1;
    int max_sweeps_opt = 0;   // 0 = (max_level - min_level) + 1
    int coarsen_sweeps_opt = 1;  // sweeps in which coarsening may be decided (frozen: once per step)

    // pitfall 11: --min-level/--max-level/--mr-eps/--mr-reg/--mr-rel-detail are
    // already registered by samurai::initialize(); read them back from args.
    app.add_option("--case", case_name, "d1_cj_arrhenius | c1_deng_caf171_stiff_cj | c2_deng_aiaa_overdriven | accuracy_sine | sod | lax")->capture_default_str();
    app.add_option("--arm", arm, "weno | maulik | present | present_y | present_y_ctrl | ungated")->capture_default_str();
    app.add_option("--uniform", uniform, "1 = no adaptation, every leaf at max-level")->capture_default_str();
    app.add_option("--static-two-level", static_two_level,
                   "1 = static grid: min-level for x < x_split, max-level for x >= x_split, never adapted")
        ->capture_default_str();
    app.add_option("--x-split", x_split_in, "position of the level jump in folded coordinates (<0 = 0.5)")->capture_default_str();
    app.add_option("--lambda", lam, "WENO-ZI lambda")->capture_default_str();
    app.add_option("--cfl", cfl, "CFL number")->capture_default_str();
    app.add_option("--beta", beta_thinc, "THINC beta")->capture_default_str();
    app.add_option("--eta-c", eta_c, "criterion amplitude threshold")->capture_default_str();
    app.add_option("--alpha-c", alpha_c, "criterion cross-scale exponent")->capture_default_str();
    app.add_option("--k-max", k_max, "criterion ancestor depth")->capture_default_str();
    app.add_option("--c-th", c_th, "density-detail share threshold")->capture_default_str();
    app.add_option("--cy-th", cY_th, "Y-detail share threshold")->capture_default_str();
    app.add_option("--t-end", tend_override, "override final (folded) time")->capture_default_str();
    app.add_option("--metrics-file", metrics, "JSON metrics output")->capture_default_str();
    app.add_option("--dump-csv", dump_csv, "final leaf state CSV")->capture_default_str();
    app.add_option("--ref-csv", ref_csv, "uniform level-14 reference CSV")->capture_default_str();
    app.add_option("--h5", h5_prefix, "HDF5 output prefix")->capture_default_str();
    app.add_option("--tree-caliber", tree_caliber, "frozen (Wavelet.h thresholding) | samurai (library criterion)")->capture_default_str();
    app.add_option("--react-step", react_step, "exact (frozen-T exponential, production) | euler (explicit Euler, control arm)")->capture_default_str();
    app.add_option("--react-substeps", react_substeps, "explicit Euler sub-steps per half step (0 = auto, K h <= 0.5)")->capture_default_str();
    app.add_option("--mr-pw", mr_pw, "Harten safety-zone exponent p_w (ratio 2^(2 p_w)); frozen production value 1.5")->capture_default_str();
    app.add_option("--tree-pred", tree_pred, "detail prediction stencil: 5 (frozen) or 3 (samurai)")->capture_default_str();
    app.add_option("--tree-nbr", tree_nbr, "1 = a triggered cell also keeps the neighbours' adjacent children")->capture_default_str();
    app.add_option("--tree-include-y", tree_incl_y, "1 = Y channel enters the tree budget (frozen mr_include_y=direct)")->capture_default_str();
    app.add_option("--gate-eta-y", gate_eta_y, "1 = e_Y enters the criterion's amplitude budget only (frozen mr_include_y=direct)")->capture_default_str();
    app.add_option("--grad-width", grad_width, "graded-closure width (samurai default 1; frozen keeps a +-2 halo at every coarser level)")->capture_default_str();
    app.add_option("--max-sweeps", max_sweeps_opt, "adaptation sweeps per step (0 = max_level-min_level+1)")->capture_default_str();
    app.add_option("--coarsen-sweeps", coarsen_sweeps_opt, "sweeps that may decide coarsening (1 = frozen: once per step; 99 = every sweep)")->capture_default_str();

    SAMURAI_PARSE(argc, argv);

    constexpr auto no_level = std::numeric_limits<std::size_t>::max();
    if (samurai::args::min_level != no_level) min_level = samurai::args::min_level;
    if (samurai::args::max_level != no_level) max_level = samurai::args::max_level;
    if (!std::isinf(samurai::args::epsilon)) eps = samurai::args::epsilon;
    if (!std::isinf(samurai::args::regularity)) regularity = samurai::args::regularity;

    const CaseDef cs = make_case(case_name);
    CH.gam = cs.gam; CH.q0 = cs.q0; CH.tign = cs.tign; CH.rate = cs.rate; CH.model = cs.model;
    const double Tf = (tend_override > 0.0) ? tend_override : cs.t_end;

    GateParams gp;
    gp.eta_c = eta_c; gp.alpha_c = alpha_c; gp.k_max = k_max; gp.c_th = c_th; gp.cY_th = cY_th;
    gp.beta0 = beta_thinc;
    gp.eta_Y = (gate_eta_y != 0);
    // arm A1 (`maulik`): level-dependent linearisation of the WENO weights ON,
    // THINC/BVD OFF.  Everything else is identical to arm `weno`.
    LevelLin ll;
    ll.min_level = min_level;
    ll.max_level = max_level;
    ThetaCensus thc;

    if (arm == "weno") gp.off = true;
    else if (arm == "maulik") { gp.off = true; ll.on = true; }
    else if (arm == "present") { }
    else if (arm == "present_y") gp.use_Y = true;
    else if (arm == "present_y_ctrl") { gp.use_Y = true; gp.ctrl = true; }
    else if (arm == "ungated") gp.ungated = true;
    else throw std::runtime_error("unknown arm " + arm);


    ReactParams rx;
    if (react_step == "exact") rx.euler = false;
    else if (react_step == "euler") rx.euler = true;
    else throw std::runtime_error("unknown --react-step " + react_step);
    rx.nsub = react_substeps;

    TreeParams tp;
    TreeCounters tc;
    if (tree_caliber == "frozen") tp.frozen = true;
    else if (tree_caliber == "samurai") tp.frozen = false;
    else throw std::runtime_error("unknown --tree-caliber " + tree_caliber);
    tp.pw = mr_pw; tp.pred = tree_pred; tp.nbr = (tree_nbr != 0); tp.incl_Y = (tree_incl_y != 0);
    tp.eps = eps; tp.max_level = max_level;

    const samurai::Box<double, dim> box({0.0}, {1.0});
    auto config = samurai::mesh_config<dim, PRED_RADIUS>().min_level(min_level).max_level(max_level).periodic(cs.periodic).max_stencil_radius(4).graduation_width(static_cast<std::size_t>(grad_width));
    auto mesh   = samurai::mra::make_mesh(box, config);

    // --- static two-level grid (PREREG_gks_vs_solform_crosslevel_2026-09-19
    // sec.1).  mra::make_mesh always starts uniform at max_level, so the left
    // part is coarsened once; make_graduation closes the jump by samurai's own
    // rule.  Built here once and never touched again.
    const double x_split = (x_split_in > 0.0) ? x_split_in : 0.5;
    const bool frozen_mesh = (uniform != 0) || (static_two_level != 0);
    if (static_two_level)
    {
        using mesh_t_first        = std::decay_t<decltype(mesh)>;
        using mesh_id_first       = samurai::MRMeshId;
        const std::uint8_t K_KEEP = static_cast<std::uint8_t>(samurai::CellFlag::keep);
        const std::uint8_t K_CRS  = static_cast<std::uint8_t>(samurai::CellFlag::coarsen);
        auto tag0                 = samurai::make_scalar_field<std::uint8_t>("tag0", mesh);
        tag0.resize();
        tag0.fill(0);
        samurai::for_each_cell(mesh[mesh_id_first::cells],
                               [&](auto& c) { tag0[c] = (c.center(0) < x_split) ? K_CRS : K_KEEP; });
        auto ca0 = samurai::update_cell_array_from_tag(mesh[mesh_id_first::cells], tag0);
        samurai::make_graduation(ca0,
                                 mesh.domain_pyramid(),
                                 mesh.mpi_neighbourhood(),
                                 mesh.periodicity(),
                                 mesh.graduation_width(),
                                 mesh.max_stencil_radius());
        mesh_t_first m0{ca0, mesh};
        mesh.swap(m0);
    }

    auto q = samurai::make_vector_field<double, NC>("q", mesh);
    q.resize();
    samurai::make_bc<Outflow<8>>(q);

    auto set_ic = [&]()
    {
        double qL[NC], qR[NC];
        prim_to_cons(cs.rhoL, cs.uL, cs.pL, cs.YL, cs.gam, cs.q0, qL);
        prim_to_cons(cs.rhoR, cs.uR, cs.pR, cs.YR, cs.gam, cs.q0, qR);
        double* d = q.data();
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const double a = cell.center(0) - 0.5 * cell.length;
                                   const double b = a + cell.length;
                                   if (cs.sine)
                                   {
                                       const std::size_t fs = static_cast<std::size_t>(cell.index);
                                       double qs[NC];
                                       prim_to_cons(sine_cell_average(a, cell.length), cs.uL, cs.pL, 0.0, cs.gam, cs.q0, qs);
                                       for (std::size_t c = 0; c < NC; ++c) d[fs * NC + c] = qs[c];
                                       return;
                                   }
                                   double wl = 0.0;
                                   if (b <= cs.x0) wl = 1.0;
                                   else if (a >= cs.x0) wl = 0.0;
                                   else wl = (cs.x0 - a) / cell.length;
                                   const std::size_t f = static_cast<std::size_t>(cell.index);
                                   for (std::size_t c = 0; c < NC; ++c) d[f * NC + c] = wl * qL[c] + (1.0 - wl) * qR[c];
                               });
    };
    set_ic();

    auto MRadaptation = samurai::make_MRAdapt(q);
    auto mra_cfg      = samurai::mra_config().epsilon(eps).regularity(regularity).relative_detail(true);

    auto q1  = samurai::make_vector_field<double, NC>("q1", mesh);
    auto q2  = samurai::make_vector_field<double, NC>("q2", mesh);
    auto rhs = samurai::make_vector_field<double, NC>("rhs", mesh);
    // every field whose ghosts are read must carry the boundary condition, or
    // update_ghost_mr leaves the outer ghosts at their NaN initialisation
    samurai::make_bc<Outflow<8>>(q1);
    samurai::make_bc<Outflow<8>>(q2);

    // scalar primitive fields and their details, allocated once (PREREG sec.2:
    // separate rho/p/u/Y detail fields feed the criterion only)
    auto fr = samurai::make_scalar_field<double>("prim_rho", mesh);
    auto fp = samurai::make_scalar_field<double>("prim_p", mesh);
    auto fu = samurai::make_scalar_field<double>("prim_u", mesh);
    auto fy = samurai::make_scalar_field<double>("prim_Y", mesh);
    auto dr = samurai::make_scalar_field<double>("d_rho", mesh);
    auto dp = samurai::make_scalar_field<double>("d_p", mesh);
    auto du = samurai::make_scalar_field<double>("d_u", mesh);
    auto dy = samurai::make_scalar_field<double>("d_Y", mesh);
    const bool need_gate = !(gp.off || gp.ungated);

    auto resize_all = [&]()
    {
        q1.resize(); q2.resize(); rhs.resize();
        if (need_gate) { fr.resize(); fp.resize(); fu.resize(); fy.resize(); dr.resize(); dp.resize(); du.resize(); dy.resize(); }
    };
    resize_all();

    // ------------------------------------------------------------------
    // detail read-out for the criterion (M4 route, M3_M4_results.md sec.3):
    // separate scalar detail fields for rho, p, u, Y, normalized by
    // sec3_scheme_zh.tex Eq.(erelative).
    // ------------------------------------------------------------------
    constexpr double SENTINEL = -1.0e300;
    constexpr double EPS0 = 1.0e-8;
    GateData gd;
    EtaCensus census;
    std::size_t n_detail_cells = 0;

    // --- samurai caliber: details of the four PRIMITIVE fields through the
    // library's own compute_detail (radius-1, 3-point prediction).  Kept so the
    // pre-2026-09-15 runs stay reproducible with --tree-caliber samurai.
    auto build_gate_data_samurai = [&]()
    {
        using mesh_id_t = samurai::MRMeshId;
        gd.lvl.assign(max_level + 2, EtaMap{});
        if (gp.off || gp.ungated) return;

        dr.fill(SENTINEL); dp.fill(SENTINEL); du.fill(SENTINEL); dy.fill(SENTINEL);

        const double* qd = q.data();
        double* pr = fr.data(); double* pp = fp.data(); double* pu = fu.data(); double* py = fy.data();
        samurai::for_each_cell(mesh[mesh_id_t::all_cells],
                               [&](auto& cell)
                               {
                                   const std::size_t f = static_cast<std::size_t>(cell.index);
                                   const double* s = qd + f * NC;
                                   const double rho = s[0];
                                   if (!(rho > 0.0) || !std::isfinite(rho))
                                   {
                                       pr[f] = 0.0; pp[f] = 0.0; pu[f] = 0.0; py[f] = 0.0;
                                       return;
                                   }
                                   pr[f] = rho;
                                   pu[f] = s[1] / rho;
                                   pp[f] = (CH.gam - 1.0) * (s[2] - 0.5 * s[1] * s[1] / rho - CH.q0 * s[3]);
                                   py[f] = s[3] / rho;
                               });

        const std::size_t l0 = (min_level > 0) ? min_level - 1 : 0;
        for (std::size_t level = l0; level < max_level; ++level)
        {
            auto set = samurai::intersection(mesh[mesh_id_t::all_cells][level],
                                             samurai::union_(mesh[mesh_id_t::cells][level + 1],
                                                             mesh[mesh_id_t::cells][level + 2]))
                           .on(level);
            set.apply_op(samurai::compute_detail(dr, fr));
            set.apply_op(samurai::compute_detail(dp, fp));
            set.apply_op(samurai::compute_detail(du, fu));
            set.apply_op(samurai::compute_detail(dy, fy));
        }

        n_detail_cells = 0;
        const double* ddr = dr.data(); const double* ddp = dp.data();
        const double* ddu = du.data(); const double* ddy = dy.data();
        samurai::for_each_cell(mesh[mesh_id_t::all_cells],
                               [&](auto& cell)
                               {
                                   const std::size_t f = static_cast<std::size_t>(cell.index);
                                   if (ddr[f] == SENTINEL || ddp[f] == SENTINEL) return;
                                   const double rho = pr[f], p = pp[f], u = pu[f], Y = py[f];
                                   const double rho_h = rho - ddr[f], p_h = p - ddp[f], u_h = u - ddu[f];
                                   const double mr = std::max(std::fabs(rho), std::fabs(rho_h));
                                   const double mp = std::max(std::fabs(p), std::fabs(p_h));
                                   const double f_rho = EPS0 * mr, f_p = EPS0 * mp, f_u = EPS0;
                                   EtaRec r;
                                   r.e_rho = (mr > 0.0) ? std::fabs(ddr[f]) / std::max(mr, f_rho) : 0.0;
                                   r.e_p   = (mp > 0.0) ? std::fabs(ddp[f]) / std::max(mp, f_p) : 0.0;
                                   const double c_loc = std::sqrt(CH.gam * std::max(std::max(p, p_h), f_p)
                                                                  / std::max(std::min(rho, rho_h), f_rho));
                                   const double den_u = std::max({c_loc, std::fabs(u), std::fabs(u_h), f_u});
                                   r.e_u = (den_u > 0.0) ? std::fabs(ddu[f]) / den_u : 0.0;
                                   r.e_Y = std::fabs(ddy[f]);
                                   if (!std::isfinite(r.e_rho) || !std::isfinite(r.e_p) || !std::isfinite(r.e_u) || !std::isfinite(r.e_Y)) return;
                                   (void)Y;
                                   if (cell.level < gd.lvl.size())
                                   {
                                       r.eta = std::max(std::max(r.e_rho, r.e_p), std::max(r.e_u, r.e_Y));
                                       gd.lvl[cell.level][static_cast<long long>(cell.indices[0])] = r;
                                       n_detail_cells++;
                                   }
                               });
    };

    // --- frozen caliber: detail of the CONSERVED state from the 5-point
    // prediction of the parent level, then the physical-primitive
    // normalization of Wavelet.h::details_calculation, verbatim.  Feeds BOTH
    // the tree (eta) and the admission criterion (e_rho, e_p, e_u, e_Y), which
    // is what the frozen code does: v1_admit_thinc reads the very mr_eta /
    // mr_e_rho / mr_e_p that hartens_predictive_thresholding thresholds.
    using ValMap = std::unordered_map<long long, std::array<double, NC>>;
    std::vector<ValMap> vals;   // projected value tree, one map per level
    auto build_gate_data_frozen = [&]()
    {
        using mesh_id_t = samurai::MRMeshId;
        constexpr double XI1 = -22.0 / 128.0, XI2 = 3.0 / 128.0;  // Wavelet.h:496
        gd.lvl.assign(max_level + 2, EtaMap{});
        // ---------------------------------------------------------------
        // Value tree built by EXACT projection from the leaves, one map per
        // level, min_level..max_level.  The frozen code's tree stores exactly
        // this (every non-leaf cell carries the mean of its children), and the
        // cross-scale re-open branch reads the detail TWO levels up, so the
        // chain has to exist that deep.  Reading samurai's `all_cells` instead
        // does not: on a uniform level-9 mesh it carries values only on levels
        // 8 and 9 (measured: eta_cells_per_level = [..,172032,344064]), so the
        // k=2 ancestor is missing on 99.94 % of the faces and the branch --
        // which supplies 80 % of the frozen code's rescues -- is dead.
        // Projection (restriction) is exact for finite-volume means, so this
        // tree IS the frozen code's, independent of samurai's ghost policy.
        // ---------------------------------------------------------------
        vals.assign(max_level + 1, ValMap{});
        {
            const double* qd0 = q.data();
            samurai::for_each_cell(mesh[mesh_id_t::cells],
                                   [&](auto& cell)
                                   {
                                       const std::size_t L = cell.level;
                                       if (L >= vals.size()) return;
                                       const double* sp = qd0 + static_cast<std::size_t>(cell.index) * NC;
                                       std::array<double, NC> v;
                                       for (std::size_t c = 0; c < NC; ++c) v[c] = sp[c];
                                       vals[L][static_cast<long long>(cell.indices[0])] = v;
                                   });
            for (std::size_t L = max_level; L > min_level; --L)
            {
                std::unordered_map<long long, std::pair<std::array<double, NC>, int>> acc;
                for (const auto& kv : vals[L])
                {
                    auto& a = acc[kv.first >> 1];
                    if (a.second == 0) a.first.fill(0.0);
                    for (std::size_t c = 0; c < NC; ++c) a.first[c] += kv.second[c];
                    a.second++;
                }
                for (const auto& kv : acc)
                {
                    if (vals[L - 1].count(kv.first)) continue;
                    if (kv.second.second != 2) tc.proj_single++;
                    std::array<double, NC> v;
                    for (std::size_t c = 0; c < NC; ++c) v[c] = kv.second.first[c] / static_cast<double>(kv.second.second);
                    vals[L - 1][kv.first] = v;
                }
            }
        }
        // zeroth-order extrapolation outside the domain (bc = 2, transmissive);
        // inside, a missing same-level neighbour falls back to the coarser cell
        // that covers it, which is what the frozen tree's graded closure keeps.
        auto val = [&](std::size_t l, long long i) -> const double*
        {
            if (l >= vals.size() || l < min_level) return nullptr;
            const long long nmax = (1LL << l) - 1;
            long long j = (i < 0) ? 0 : ((i > nmax) ? nmax : i);
            std::size_t LL = l;
            for (;;)
            {
                auto it = vals[LL].find(j);
                if (it != vals[LL].end()) { if (LL != l) tc.coarse_sub++; return it->second.data(); }
                if (LL <= min_level) return nullptr;
                --LL; j >>= 1;
            }
        };
        n_detail_cells = 0;
        for (std::size_t Lv = min_level + 1; Lv <= max_level; ++Lv)
        for (const auto& vkv : vals[Lv])
                               {
                                   const std::size_t L = Lv;
                                   const long long i  = vkv.first;
                                   const long long ip = i >> 1;                      // floor division
                                   const double* sc = vkv.second.data();
                                   const double* p0 = val(L - 1, ip);
                                   if (!sc) continue;
                                   if (!p0) { tc.no_parent++; continue; }
                                   const double* pl1 = val(L - 1, ip - 1);
                                   const double* pr1 = val(L - 1, ip + 1);
                                   const double* pl2 = val(L - 1, ip - 2);
                                   const double* pr2 = val(L - 1, ip + 2);
                                   const double sgn = ((i & 1LL) == 0) ? 1.0 : -1.0;  // left child +, right -
                                   double qh[NC];
                                   if (tp.pred == 5 && pl1 && pr1 && pl2 && pr2)
                                   {
                                       for (std::size_t c = 0; c < NC; ++c)
                                           qh[c] = p0[c] + sgn * (XI1 * (pr1[c] - pl1[c]) + XI2 * (pr2[c] - pl2[c]));
                                   }
                                   else if (pl1 && pr1)
                                   {
                                       if (tp.pred == 5) tc.pred3_fallback++;
                                       for (std::size_t c = 0; c < NC; ++c) qh[c] = p0[c] - sgn * 0.125 * (pr1[c] - pl1[c]);
                                   }
                                   else { tc.no_stencil++; continue; }

                                   const double r0 = sc[0], r1 = qh[0];
                                   const double rsc = std::max(std::fabs(r0), std::fabs(r1));
                                   const double f_rho = EPS0 * rsc, f_u = EPS0;
                                   if (!(r0 > f_rho * 1.0e-4) || !(r1 > f_rho * 1.0e-4)) { tc.bad_state++; continue; }
                                   const double u0 = sc[1] / r0, u1 = qh[1] / r1;
                                   const double p0v = (CH.gam - 1.0) * (sc[2] - 0.5 * sc[1] * u0 - CH.q0 * sc[3]);
                                   const double p1v = (CH.gam - 1.0) * (qh[2] - 0.5 * qh[1] * u1 - CH.q0 * qh[3]);
                                   if (!(p0v > 0.0) || !(p1v > 0.0)) { tc.bad_state++; continue; }
                                   const double f_p = EPS0 * std::max(std::fabs(p0v), std::fabs(p1v));
                                   EtaRec r;
                                   r.e_rho = std::fabs(r0 - r1) / std::max({std::fabs(r0), std::fabs(r1), f_rho});
                                   r.e_p   = std::fabs(p0v - p1v) / std::max({std::fabs(p0v), std::fabs(p1v), f_p});
                                   const double c_loc = std::sqrt(CH.gam * std::max({p0v, p1v, f_p}) / std::max(std::min(r0, r1), f_rho));
                                   r.e_u = std::fabs(u0 - u1) / std::max({c_loc, std::fabs(u0), std::fabs(u1), f_u});
                                   r.e_Y = std::fabs(sc[3] / r0 - qh[3] / r1);       // mr_include_y = direct
                                   if (!std::isfinite(r.e_rho) || !std::isfinite(r.e_p) || !std::isfinite(r.e_u) || !std::isfinite(r.e_Y))
                                   { tc.bad_state++; continue; }
                                   r.eta = std::max(r.e_rho, std::max(r.e_p, r.e_u));
                                   if (tp.incl_Y) r.eta = std::max(r.eta, r.e_Y);
                                   if (L < gd.lvl.size())
                                   {
                                       gd.lvl[L][i] = r;
                                       n_detail_cells++;
                                       if (census.n_above.size() <= L)
                                       {
                                           census.n_above.resize(L + 1, 0);
                                           census.n_cells.resize(L + 1, 0);
                                           census.eta_max.resize(L + 1, 0.0);
                                       }
                                       census.n_cells[L]++;
                                       if (r.eta >= gp.eta_c) census.n_above[L]++;
                                       census.eta_max[L] = std::max(census.eta_max[L], r.eta);
                                   }
                               }
        tc.detail_cells = static_cast<long long>(n_detail_cells);
    };

    auto build_gate_data = [&]()
    {
        if (tp.frozen) build_gate_data_frozen();
        else build_gate_data_samurai();
    };

    // -----------------------------------------------------------------------
    // frozen-caliber mesh adaptation: one Harten sweep, written out because
    // samurai's Adapt::harten() hard-codes mr_criteria_op (4*eps_l, no safety
    // zone).  Everything else -- tag finalization, update_cell_array_from_tag,
    // make_graduation, update_fields -- is the library's, so the mesh produced
    // is a legal samurai MRMesh.
    auto tag = samurai::make_scalar_field<std::uint8_t>("tag", mesh);
    using mesh_t_local = std::decay_t<decltype(mesh)>;
    const std::uint8_t F_KEEP    = static_cast<std::uint8_t>(samurai::CellFlag::keep);
    const std::uint8_t F_COARSEN = static_cast<std::uint8_t>(samurai::CellFlag::coarsen);
    const std::uint8_t F_REFINE  = static_cast<std::uint8_t>(samurai::CellFlag::refine);

    auto frozen_adapt_step = [&](bool allow_coarsen) -> bool
    {
        using mesh_id_t = samurai::MRMeshId;
        tag.resize();
        tag.fill(0);
        samurai::for_each_cell(mesh[mesh_id_t::cells], [&](auto& c) { tag[c] = F_KEEP; });
        samurai::update_ghost_mr(q);
        build_gate_data_frozen();
        tc.adapt_iters++;
        tc.sweep_refine = 0; tc.sweep_coarsen = 0;

        const double S = std::pow(2.0, 2.0 * tp.pw);
        auto trig = [&](std::size_t L, long long i, double fac) -> bool
        {
            const EtaRec* r = gd.get(L, i);
            return r && (r->eta >= fac * tp.eps_l(L));
        };
        auto refine_pred = [&](std::size_t L, long long i) -> bool
        {
            if (trig(L, i, 1.0)) return true;
            if (tp.nbr && (trig(L, i - 1, 1.0) || trig(L, i + 1, 1.0))) return true;
            if (L >= 1)
            {
                const long long ip = i >> 1;
                if (trig(L - 1, ip, S)) return true;
                if (tp.nbr && (trig(L - 1, ip - 1, S) || trig(L - 1, ip + 1, S))) return true;
            }
            return false;
        };
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& c)
                               {
                                   const std::size_t L = c.level;
                                   const long long i   = static_cast<long long>(c.indices[0]);
                                   if (L < max_level && refine_pred(L, i)) { tag[c] = static_cast<std::uint8_t>(F_KEEP | F_REFINE); tc.refine_tags++; tc.sweep_refine++; return; }
                                   if (L > min_level && allow_coarsen)
                                   {
                                       if (!gd.get(L - 1, i >> 1)) { tc.undecidable++; return; }   // no detail -> keep
                                       if (!refine_pred(L - 1, i >> 1)) { tag[c] = F_COARSEN; tc.coarsen_tags++; tc.sweep_coarsen++; }
                                   }
                               });

        for (std::size_t level = max_level; level > 0; --level)
        {
            auto keep_subset = samurai::intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);
            keep_subset.apply_op(samurai::maximum(tag));
        }

        auto new_ca = samurai::update_cell_array_from_tag(mesh[mesh_id_t::cells], tag);
        samurai::make_graduation(new_ca,
                                 mesh.domain_pyramid(),
                                 mesh.mpi_neighbourhood(),
                                 mesh.periodicity(),
                                 mesh.graduation_width(),
                                 mesh.max_stencil_radius());
        if (mesh[mesh_id_t::cells] == new_ca) { tc.fixed_point++; return true; }
        mesh_t_local new_mesh{new_ca, mesh};
        samurai::update_fields(new_mesh, q);
        mesh.swap(new_mesh);
        tc.regrids++;
        return false;
    };

    const std::size_t max_sweeps = (max_sweeps_opt > 0) ? static_cast<std::size_t>(max_sweeps_opt) : (max_level - min_level + 1);
    const std::size_t coarsen_sweeps = static_cast<std::size_t>(std::max(0, coarsen_sweeps_opt));
    auto adapt_mesh = [&]()
    {
        if (!tp.frozen) { MRadaptation(mra_cfg); return; }
        tc.calls++;
        // one level of refinement per sweep, plus one sweep to see the fixed
        // point; samurai's own Adapt stops one sweep earlier, which on a mesh
        // that still has to grow never reports convergence.
        std::size_t used = 0;
        for (std::size_t it = 0; it < max_sweeps; ++it)
        {
            ++used;
            if (frozen_adapt_step(it < coarsen_sweeps)) break;
        }
        if (tc.sweep_hist.size() < max_sweeps + 1) tc.sweep_hist.assign(max_sweeps + 1, 0);
        tc.sweep_hist[used]++;
        tc.last_refine += tc.sweep_refine;      // tags set in the LAST sweep of this call
        tc.last_coarsen += tc.sweep_coarsen;
    };

    if (!frozen_mesh)
    {
        for (int it = 0; it < 3; ++it) { adapt_mesh(); q.resize(); set_ic(); }
        resize_all();
    }

    // ------------------------------------------------------------------
    // reference solution (uniform level 14, same code) for the L1 metric
    // ------------------------------------------------------------------
    std::vector<double> ref_rho, ref_p, ref_Y;
    std::size_t ref_n = 0;
    if (!ref_csv.empty())
    {
        std::ifstream f(ref_csv);
        std::string line;
        std::getline(f, line); // header
        while (std::getline(f, line))
        {
            if (line.empty()) continue;
            for (auto& ch : line) if (ch == ',') ch = ' ';
            std::istringstream is(line);
            double x, lv, rho, u, p, Y;
            if (!(is >> x >> lv >> rho >> u >> p >> Y)) continue;
            ref_rho.push_back(rho); ref_p.push_back(p); ref_Y.push_back(Y);
        }
        ref_n = ref_rho.size();
    }

    // ------------------------------------------------------------------
    // time loop
    // ------------------------------------------------------------------
    const double dx_fixed = mesh.cell_length(max_level); // dt_from_current_finest = 0
    double t = 0.0;
    std::size_t nt = 0, cell_updates = 0;
    stencil_report rep;
    GateCounters ct;
    std::vector<std::size_t> leaf_series;
    double cons0[NC] = {0, 0, 0, 0}, bacc[NC] = {0, 0, 0, 0}, react_acc = 0.0;
    double y_min_run = 1e300, y_max_run = -1e300;
    long long y_oob = 0;
    long long n_neg_p = 0;

    auto total_of = [&](double* out)
    {
        for (std::size_t c = 0; c < NC; ++c) out[c] = 0.0;
        const double* d = q.data();
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const std::size_t f = static_cast<std::size_t>(cell.index);
                                   for (std::size_t c = 0; c < NC; ++c) out[c] += d[f * NC + c] * cell.length;
                               });
    };
    total_of(cons0);

    // Strang half step: Y <- Y exp(-K dt_r) at frozen T (Time_Int.h::react_half_step)
    auto react_half = [&](double dt_r)
    {
        if (CH.model == 0 || !(dt_r > 0.0)) return;
        double* d = q.data();
        double dsum = 0.0;
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const std::size_t f = static_cast<std::size_t>(cell.index);
                                   double* s = d + f * NC;
                                   const double before = s[3];
                                   if (rx.euler)
                                   {
                                       const double K0 = rate_of_state(s);
                                       rx.kdt_max = std::max(rx.kdt_max, K0 * dt_r);
                                       int ns = rx.nsub;
                                       if (ns <= 0)
                                       {
                                           ns = (K0 > 0.0) ? static_cast<int>(std::ceil(K0 * dt_r / 0.5)) : 1;
                                           if (ns < 1) ns = 1;
                                           if (ns > 100000) ns = 100000;
                                       }
                                       const double h = dt_r / static_cast<double>(ns);
                                       for (int m = 0; m < ns; ++m)
                                       {
                                           const double K = rate_of_state(s);
                                           if (K > 0.0) s[3] -= K * s[3] * h;
                                       }
                                       rx.sub_max = std::max(rx.sub_max, static_cast<long long>(ns));
                                       rx.sub_sum += ns; rx.sub_n++;
                                   }
                                   else
                                   {
                                   const double K = rate_of_state(s);
                                   if (K > 0.0) s[3] *= std::exp(-K * dt_r);
                                   rx.kdt_max = std::max(rx.kdt_max, K * dt_r);
                                   }
                                   dsum += (s[3] - before) * cell.length;
                               });
        react_acc += dsum;
    };

    using field_t = decltype(q);
    double bfl[NC], bfr[NC];
    auto stage = [&](field_t& src, field_t& dst, double coef_old, double coef_new, double dt, double wflux)
    {
        samurai::update_ghost_mr(src);
        rhs.fill(0.0);
        for (std::size_t c = 0; c < NC; ++c) { bfl[c] = 0.0; bfr[c] = 0.0; }
        double dummy = 0.0;
        compute_rhs(src, rhs, gd, gp, lam, rep, ct, dummy, dummy, bfl, bfr, 0.0, 1.0, ll, thc, cs.periodic);
        for (std::size_t c = 0; c < NC; ++c) bacc[c] += wflux * dt * (bfl[c] - bfr[c]);
        const std::size_t ntot = mesh.nb_cells() * NC;
        const double* s = src.data();
        const double* o = q.data();
        const double* r = rhs.data();
        double* d = dst.data();
        for (std::size_t n = 0; n < ntot; ++n) d[n] = coef_old * o[n] + coef_new * (s[n] + dt * r[n]);
    };

    const auto wall0 = std::chrono::steady_clock::now();
    while (t < Tf - 1e-14 * std::max(1.0, Tf))
    {
        if (!frozen_mesh)
        {
            adapt_mesh();
            resize_all();
        }
        samurai::update_ghost_mr(q);
        build_gate_data();

        // dt from the fixed finest level (legacy dt_from_current_finest = 0)
        double smax = 0.0;
        {
            const double* d = q.data();
            samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                                   [&](auto& cell)
                                   {
                                       const std::size_t f = static_cast<std::size_t>(cell.index);
                                       const double* s = d + f * NC;
                                       if (!(s[0] > 0.0)) return;
                                       const double p = pressure_of(s);
                                       if (!(p > 0.0)) { n_neg_p++; return; }
                                       smax = std::max(smax, std::fabs(s[1] / s[0]) + std::sqrt(CH.gam * p / s[0]));
                                   });
        }
        if (!(smax > 0.0)) { std::cerr << "[abort] no finite wave speed at t=" << t << std::endl; break; }
        double dt = cfl * dx_fixed / smax;
        if (t + dt > Tf) dt = Tf - t;

        cell_updates += mesh.nb_cells(samurai::MRMeshId::cells);
        leaf_series.push_back(mesh.nb_cells(samurai::MRMeshId::cells));

        react_half(0.5 * dt);
        stage(q, q1, 0.0, 1.0, dt, 1.0 / 6.0);
        stage(q1, q2, 0.75, 0.25, dt, 1.0 / 6.0);
        stage(q2, q1, 1.0 / 3.0, 2.0 / 3.0, dt, 2.0 / 3.0);
        {
            const std::size_t ntot = mesh.nb_cells() * NC;
            double* dq = q.data();
            const double* s = q1.data();
            for (std::size_t n = 0; n < ntot; ++n) dq[n] = s[n];
        }
        react_half(0.5 * dt);

        {
            const double* d = q.data();
            samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                                   [&](auto& cell)
                                   {
                                       const std::size_t f = static_cast<std::size_t>(cell.index);
                                       const double* s = d + f * NC;
                                       if (!(s[0] > 0.0)) return;
                                       const double Y = s[3] / s[0];
                                       y_min_run = std::min(y_min_run, Y);
                                       y_max_run = std::max(y_max_run, Y);
                                       if (Y < -1e-12 || Y > 1.0 + 1e-12) y_oob++;
                                   });
        }

        t += dt;
        nt++;
        if (!std::isfinite(t)) break;
    }
    const auto wall1 = std::chrono::steady_clock::now();
    const double wall = std::chrono::duration<double>(wall1 - wall0).count();

    // ------------------------------------------------------------------
    // final state, sorted by x
    // ------------------------------------------------------------------
    struct Row { double x, rho, u, p, Y, eta, e_rho, e_p, e_u, e_Y; std::size_t level; };
    std::vector<Row> rows;
    rows.reserve(mesh.nb_cells(samurai::MRMeshId::cells));
    {
        const double* d = q.data();
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                               [&](auto& cell)
                               {
                                   const std::size_t f = static_cast<std::size_t>(cell.index);
                                   const double* s = d + f * NC;
                                   Row r;
                                   r.x = cell.center(0);
                                   r.level = cell.level;
                                   r.rho = s[0];
                                   r.u = (s[0] > 0.0) ? s[1] / s[0] : 0.0;
                                   r.p = pressure_of(s);
                                   r.Y = (s[0] > 0.0) ? s[3] / s[0] : 0.0;
                                   r.eta = r.e_rho = r.e_p = r.e_u = r.e_Y = 0.0;
                                   {
                                       const EtaRec* er = gd.get(cell.level, static_cast<long long>(cell.indices[0]));
                                       if (er) { r.eta = er->eta; r.e_rho = er->e_rho; r.e_p = er->e_p; r.e_u = er->e_u; r.e_Y = er->e_Y; }
                                   }
                                   rows.push_back(r);
                               });
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.x < b.x; });

    // front: rightmost Y = 0.5 crossing, linear in x between cell centres
    // (code/active/tests/detonation_diagnostics.py::front_position)
    double x_front = std::numeric_limits<double>::quiet_NaN();
    int ncross = 0;
    for (std::size_t k = 0; k + 1 < rows.size(); ++k)
    {
        if (!(rows[k].rho > 0.0) || !(rows[k + 1].rho > 0.0)) continue;
        const double y0 = rows[k].Y, y1 = rows[k + 1].Y;
        if ((y0 - 0.5) * (y1 - 0.5) < 0.0)
        {
            const double w = (0.5 - y0) / (y1 - y0);
            x_front = rows[k].x + w * (rows[k + 1].x - rows[k].x);
            ncross++;
        }
    }

    // plateau: longest run of rho inside [lo,hi]
    long long plateau_cells = 0;
    if (cs.plateau_hi > cs.plateau_lo)
    {
        long long cur = 0;
        for (const auto& r : rows)
        {
            if (r.rho >= cs.plateau_lo && r.rho <= cs.plateau_hi) { cur++; plateau_cells = std::max(plateau_cells, cur); }
            else cur = 0;
        }
    }

    double p_peak = 0.0, rho_peak = 0.0;
    for (const auto& r : rows) { p_peak = std::max(p_peak, r.p); rho_peak = std::max(rho_peak, r.rho); }

    // L1 against the uniform level-14 reference, cell-average of the reference
    // over each leaf (same formula as the frozen code's d2_l1.py)
    auto l1_against_ref = [&](int which, double xlo, double xhi) -> double
    {
        if (ref_n == 0) return std::numeric_limits<double>::quiet_NaN();
        const std::vector<double>& rv = (which == 0) ? ref_rho : ((which == 1) ? ref_p : ref_Y);
        double acc = 0.0;
        const std::size_t N = ref_n;
        for (std::size_t k = 0; k < rows.size(); ++k)
        {
            const double h = 1.0 / std::pow(2.0, static_cast<double>(rows[k].level));
            const double a = rows[k].x - 0.5 * h, b = rows[k].x + 0.5 * h;
            if (b < xlo || a > xhi) continue;
            long long i0 = static_cast<long long>(std::llround(a * static_cast<double>(N)));
            long long i1 = static_cast<long long>(std::llround(b * static_cast<double>(N)));
            i0 = std::max(0LL, std::min(static_cast<long long>(N), i0));
            i1 = std::max(i0, std::min(static_cast<long long>(N), i1));
            double refv;
            if (i1 > i0)
            {
                double s = 0.0;
                for (long long j = i0; j < i1; ++j) s += rv[static_cast<std::size_t>(j)];
                refv = s / static_cast<double>(i1 - i0);
            }
            else
            {
                const long long j = std::max(0LL, std::min(static_cast<long long>(N) - 1, i0));
                refv = rv[static_cast<std::size_t>(j)];
            }
            const double v = (which == 0) ? rows[k].rho : ((which == 1) ? rows[k].p : rows[k].Y);
            acc += std::fabs(v - refv) * h;
        }
        return acc;
    };

    const double dx14 = std::pow(2.0, -14.0);
    const double wlo = std::isfinite(x_front) ? x_front - 20.0 * dx14 : 0.0;
    const double whi = std::isfinite(x_front) ? x_front + 20.0 * dx14 : 1.0;
    const double l1_rho_dom = l1_against_ref(0, 0.0, 1.0);
    const double l1_rho_burn = l1_against_ref(0, wlo, whi);
    const double l1_p_burn = l1_against_ref(1, wlo, whi);
    const double l1_Y_burn = l1_against_ref(2, wlo, whi);

    double cons1[NC];
    total_of(cons1);
    double res[NC], res_abs[NC];
    for (std::size_t c = 0; c < NC; ++c)
    {
        double expect = cons0[c] + bacc[c];
        if (c == 3) expect += react_acc;
        const double scale = std::max(std::fabs(expect), 1e-300);
        res_abs[c] = std::fabs(cons1[c] - expect);
        res[c] = res_abs[c] / scale;
    }

    // ------------------------------------------------------------------
    // Cross-level judgement of PREREG_gks_vs_solform_crosslevel_2026-09-19:
    // error against the exact isentropic density wave (which after one full
    // period is the initial datum again) and the J2 concentration ratio, the
    // L1 error share of a window of four FINEST cells on each side of a level
    // jump divided by that window's share of the domain.  A periodic two-level
    // grid has TWO jumps, the one at x_split and the wrap-around one at
    // x = 0 == 1; both are measured, separately and as a union.
    // The norms are integral norms, sum(|e| h), and the folded domain has
    // length 1, so they are directly comparable with the HGKS arm's L1 on
    // [0,2] (there dx = 2h and the norm is divided by 2).
    // ------------------------------------------------------------------
    double l1_exact = 0.0, l2_exact = 0.0, linf_exact = 0.0;
    double j2_split = std::numeric_limits<double>::quiet_NaN();
    double j2_wrap  = std::numeric_limits<double>::quiet_NaN();
    double j2_union = std::numeric_limits<double>::quiet_NaN();
    double err_share_union = 0.0, area_share_union = 0.0;
    if (cs.sine)
    {
        const double hw = 4.0 * std::pow(2.0, -static_cast<double>(max_level));
        double es = 0.0, ew = 0.0, eu = 0.0, as = 0.0, aw = 0.0, au = 0.0;
        for (const auto& r : rows)
        {
            const double h  = std::pow(2.0, -static_cast<double>(r.level));
            const double ex = sine_cell_average(r.x - 0.5 * h, h);
            const double d  = std::fabs(r.rho - ex);
            l1_exact += d * h;
            l2_exact += d * d * h;
            linf_exact = std::max(linf_exact, d);
            const bool in_s = std::fabs(r.x - x_split) < hw;
            const bool in_w = (r.x < hw) || (1.0 - r.x < hw);
            if (in_s) { es += d * h; as += h; }
            if (in_w) { ew += d * h; aw += h; }
            if (in_s || in_w) { eu += d * h; au += h; }
        }
        l2_exact = std::sqrt(l2_exact);
        auto ratio = [&](double e, double a)
        {
            if (!(l1_exact > 0.0) || !(a > 0.0)) return std::numeric_limits<double>::quiet_NaN();
            return (e / l1_exact) / a;
        };
        j2_split = ratio(es, as);
        j2_wrap  = ratio(ew, aw);
        j2_union = ratio(eu, au);
        err_share_union  = (l1_exact > 0.0) ? eu / l1_exact : 0.0;
        area_share_union = au;
    }

    std::size_t lmin_used = max_level, lmax_used = min_level;
    for (const auto& r : rows) { lmin_used = std::min(lmin_used, r.level); lmax_used = std::max(lmax_used, r.level); }

    const double dxL = std::pow(2.0, -static_cast<double>(max_level));
    const double front_err_cells = std::isfinite(cs.front_exact) && std::isfinite(x_front)
                                       ? (x_front - cs.front_exact) / dxL
                                       : std::numeric_limits<double>::quiet_NaN();
    const double D_num = std::isfinite(x_front) ? (x_front - cs.x0) / t : std::numeric_limits<double>::quiet_NaN();
    const double D_cj = std::isfinite(cs.front_exact) ? (cs.front_exact - cs.x0) / cs.t_end : std::numeric_limits<double>::quiet_NaN();

    if (!dump_csv.empty())
    {
        std::ofstream f(dump_csv);
        f << "x,level,rho,u,p,Y,eta,e_rho,e_p,e_u,e_Y\n";
        f.precision(16);
        for (const auto& r : rows)
            f << r.x << ',' << r.level << ',' << r.rho << ',' << r.u << ',' << r.p << ',' << r.Y << ','
              << r.eta << ',' << r.e_rho << ',' << r.e_p << ',' << r.e_u << ',' << r.e_Y << '\n';
    }
    if (!h5_prefix.empty())
    {
        auto lvl = samurai::make_scalar_field<double>("level", mesh);
        lvl.resize();
        samurai::for_each_cell(mesh[samurai::MRMeshId::cells], [&](auto& cell) { lvl[cell] = static_cast<double>(cell.level); });
        samurai::save(h5_prefix, mesh, q, lvl);
    }

    std::ostringstream js;
    js.precision(12);
    auto kv = [&](const char* k, auto v) { js << "  \"" << k << "\": " << v << ",\n"; };
    js << "{\n  \"case\": \"" << cs.name << "\",\n  \"arm\": \"" << arm << "\",\n";
    kv("uniform", uniform);
    kv("min_level", min_level);            kv("max_level", max_level);
    kv("eps", eps);                        kv("regularity", regularity);
    kv("lambda", lam);                     kv("cfl", cfl);
    kv("beta_thinc", beta_thinc);          kv("eta_c", eta_c);
    kv("alpha_c", alpha_c);                kv("k_max", k_max);
    kv("c_th", c_th);                      kv("cY_th", cY_th);
    kv("t_end", t);                        kv("nsteps", nt);
    kv("n_leaves", rows.size());           kv("level_min_used", lmin_used);
    kv("level_max_used", lmax_used);       kv("n_detail_cells", n_detail_cells);
    kv("x_front", x_front);                kv("front_crossings", ncross);
    kv("front_exact", cs.front_exact);     kv("front_err_cells", front_err_cells);
    kv("front_err_phys", std::isfinite(front_err_cells) ? front_err_cells * dxL * cs.L_dom : front_err_cells);
    kv("D_num", D_num);                    kv("D_cj", D_cj);
    kv("D_ratio", D_num / D_cj);
    kv("plateau_cells", plateau_cells);
    kv("p_peak", p_peak);                  kv("rho_peak", rho_peak);
    kv("p_cj", cs.p_cj);
    kv("l1_rho_domain", l1_rho_dom);       kv("l1_rho_burn", l1_rho_burn);
    kv("l1_p_burn", l1_p_burn);            kv("l1_Y_burn", l1_Y_burn);
    kv("gate_evaluated", ct.evaluated);    kv("gate_admitted", ct.admitted);
    kv("gate_admitted_per_step", nt ? static_cast<double>(ct.admitted) / static_cast<double>(nt) : 0.0);
    kv("gate_selected", ct.selected);
    kv("gate_no_detail", ct.no_detail);    kv("gate_amp_reject", ct.amp_reject);
    kv("gate_shape_reject", ct.shape_reject);
    kv("gate_amp_pass", ct.amp_pass);      kv("gate_xs_pass", ct.xs_pass);
    kv("gate_xs_evals", ct.xs_evals);      kv("gate_xs_rescue", ct.xs_rescue);
    kv("gate_xs_rej_floor", ct.xs_rej_floor); kv("gate_xs_rej_ratio", ct.xs_rej_ratio);
    kv("gate_xs_nochain", ct.xs_nochain);
    kv("gate_nonmono_rej", ct.nonmono_rej); kv("gate_contact_rej", ct.contact_rej);
    {
        auto arr_i = [&](const char* name, const std::vector<long long>& v)
        {
            js << "  \"" << name << "\": [";
            for (std::size_t i2 = 0; i2 < v.size(); ++i2) js << (i2 ? "," : "") << v[i2];
            js << "],\n";
        };
        arr_i("eta_cells_per_level", census.n_cells);
        arr_i("eta_above_etac_per_level", census.n_above);
        js << "  \"eta_max_per_level\": [";
        for (std::size_t i2 = 0; i2 < census.eta_max.size(); ++i2) js << (i2 ? "," : "") << census.eta_max[i2];
        js << "],\n";
    }
    kv("ctrl_beta_mean", ct.beta_n ? ct.beta_sum / static_cast<double>(ct.beta_n) : 0.0);
    kv("ctrl_beta_max", ct.beta_max_seen);
    kv("ctrl_dbeta_max", ct.ctrl_dbeta_max);
    kv("ctrl_dbeta_nonzero", ct.ctrl_dbeta_nonzero);
    kv("Y_min", y_min_run);                kv("Y_max", y_max_run);
    kv("Y_OOB", y_oob);                    kv("neg_pressure_cells", n_neg_p);
    kv("res_rho", res[0]);                 kv("res_rhou", res[1]);
    kv("res_E", res[2]);                   kv("res_rhoY", res[3]);
    kv("res_abs_rho", res_abs[0]);         kv("res_abs_rhou", res_abs[1]);
    kv("res_abs_E", res_abs[2]);           kv("res_abs_rhoY", res_abs[3]);
    kv("static_two_level", static_two_level);
    kv("x_split", x_split);
    kv("l1_exact", l1_exact);              kv("l2_exact", l2_exact);
    kv("linf_exact", linf_exact);
    kv("j2_split", j2_split);              kv("j2_wrap", j2_wrap);
    kv("j2_union", j2_union);
    kv("err_share_union", err_share_union); kv("area_share_union", area_share_union);
    kv("wall_per_cell_step", (cell_updates > 0) ? wall / static_cast<double>(cell_updates) : 0.0);
    kv("stencil_intervals", rep.intervals);
    kv("stencil_short_left", rep.short_left);
    kv("stencil_short_right", rep.short_right);
    kv("stencil_worst_missing", rep.worst_missing);
    kv("hllc_fallback", rep.hllc_fallback);
    kv("char_fallback", rep.char_fallback);
    kv("cell_updates", cell_updates);
    js << "  \"tree_caliber\": \"" << tree_caliber << "\",\n";
    kv("prediction_stencil_radius", PRED_RADIUS);
    kv("mr_pw", tp.pw);                    kv("tree_pred", tp.pred);
    kv("tree_nbr", tp.nbr ? 1 : 0);        kv("tree_include_y", tp.incl_Y ? 1 : 0);
    kv("mean_leaves", nt ? static_cast<double>(cell_updates) / static_cast<double>(nt) : 0.0);
    kv("tree_adapt_iters", tc.adapt_iters); kv("tree_regrids", tc.regrids);
    kv("tree_adapt_calls", tc.calls);      kv("tree_fixed_point", tc.fixed_point);
    kv("tree_refine_tags", tc.refine_tags); kv("tree_coarsen_tags", tc.coarsen_tags);
    kv("tree_undecidable", tc.undecidable);
    kv("tree_max_sweeps", max_sweeps);
    kv("tree_coarsen_sweeps", coarsen_sweeps);
    {
        const std::size_t ns = leaf_series.size();
        js << "  \"leaves_quartile_mean\": [";
        for (int qi = 0; qi < 4; ++qi)
        {
            const std::size_t a = ns * static_cast<std::size_t>(qi) / 4, b = ns * static_cast<std::size_t>(qi + 1) / 4;
            double acc = 0.0;
            for (std::size_t m = a; m < b; ++m) acc += static_cast<double>(leaf_series[m]);
            js << (qi ? "," : "") << (b > a ? acc / static_cast<double>(b - a) : 0.0);
        }
        js << "],\n";
        kv("leaves_first_step", ns ? leaf_series[0] : 0);
    }
    kv("tree_last_sweep_refine", tc.last_refine);
    kv("tree_last_sweep_coarsen", tc.last_coarsen);
    kv("gate_eta_y", gp.eta_Y ? 1 : 0);    kv("grad_width", grad_width);
    js << "  \"react_step\": \"" << react_step << "\",\n";
    kv("react_substeps_opt", react_substeps);
    kv("react_substeps_max", rx.sub_max);
    kv("react_substeps_mean", rx.sub_n ? static_cast<double>(rx.sub_sum) / static_cast<double>(rx.sub_n) : 0.0);
    kv("react_kdt_max", rx.kdt_max);
    kv("level_linearised", ll.on ? 1 : 0);
    kv("theta_w_min", (thc.theta_max < 0.0) ? 1.0 : thc.theta_min);
    kv("theta_w_max", (thc.theta_max < 0.0) ? 1.0 : thc.theta_max);
    kv("theta_w_cells_lin", thc.cells_lin);
    kv("theta_w_cells_total", thc.cells_all);
    {
        js << "  \"theta_w_cells_per_level\": [";
        for (std::size_t i2 = 0; i2 < thc.cells_per_level.size(); ++i2) js << (i2 ? "," : "") << thc.cells_per_level[i2];
        js << "],\n";
    }
    {
        js << "  \"tree_sweep_hist\": [";
        for (std::size_t i2 = 0; i2 < tc.sweep_hist.size(); ++i2) js << (i2 ? "," : "") << tc.sweep_hist[i2];
        js << "],\n";
        std::vector<long long> per_level(max_level + 1, 0);
        for (const auto& r : rows) if (r.level <= max_level) per_level[r.level]++;
        js << "  \"leaves_per_level\": [";
        for (std::size_t i2 = 0; i2 < per_level.size(); ++i2) js << (i2 ? "," : "") << per_level[i2];
        js << "],\n";
    }
    kv("tree_pred3_fallback", tc.pred3_fallback);
    kv("tree_no_stencil", tc.no_stencil);  kv("tree_no_parent", tc.no_parent);
    kv("tree_bad_state", tc.bad_state);
    kv("tree_proj_single", tc.proj_single);
    kv("tree_coarse_sub", tc.coarse_sub);
    kv("wall_s", wall);
    js << "  \"Mcups\": " << (wall > 0 ? static_cast<double>(cell_updates) / wall / 1e6 : 0.0) << "\n}\n";

    std::cout << js.str();
    if (!metrics.empty()) { std::ofstream f(metrics); f << js.str(); }

    samurai::finalize();
    return 0;
}
