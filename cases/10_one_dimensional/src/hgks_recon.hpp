// hgks_recon.hpp -- WENO5-AO(5,3) reconstruction + characteristic projection,
// shared verbatim by the uniform-grid driver (hgks_1d_uniform.cpp) and the
// samurai driver (hgks_1d_samurai.cpp).
//
// The whole content of this header was MOVED, unchanged line by line, out of
// hgks_1d_uniform.cpp on 2026-09-19 (milestone M3).  The point of the move is
// that the two drivers cannot silently drift apart: the milestone M3 criterion
// compares their face fluxes to 1e-12, which only means something if the
// reconstruction they feed the GKS kernel is literally the same code.
//
// The arithmetic GROUPING of every expression is the reference solver's
// (GKS_limiter/gks2d-str, weno_5th_ao_left/right and WENO5_AO); do not
// "simplify" it -- see docs/hgks_port/M2_kernel_verification.md 3.
//
// Algorithms: Balsara-Garg-Shu / Zhu & Qiu, JCP 318 (2016) 110-121 (WENO-AO),
// Toro eq. 3.16-3.17 (Euler eigenvectors).

#ifndef HGKS_RECON_HPP
#define HGKS_RECON_HPP

#include <cmath>

namespace hgksr {

// ------------------------------------------------------------ primitive I/O --

inline void con_to_prim(const double W[3], double gamma, double P[3])
{
    P[0] = W[0];
    P[1] = W[1] / W[0];
    P[2] = (gamma - 1.0) * (W[2] - 0.5 * W[1] * W[1] / W[0]);
}

inline void prim_to_con(const double P[3], double gamma, double W[3])
{
    W[0] = P[0];
    W[1] = P[0] * P[1];
    // grouping as in the reference (function.cpp DensityE)
    W[2] = P[0] * (P[2] / P[0] / (gamma - 1.0) + 0.5 * (P[1] * P[1]));
}

// ------------------------------------------------ characteristic projection --
//
// Left/right eigenvector matrices of the 1D Euler Jacobian evaluated at a base
// primitive state (rho, u, p).  Standard textbook form (Toro, eq. 3.16-3.17).

inline void to_characteristic(const double base[3], double gamma,
                       const double W[3], double C[3])
{
    const double c    = std::sqrt(gamma * base[2] / base[0]);
    const double u    = base[1];
    const double gm1  = gamma - 1.0;
    const double alfa = gm1 / (2.0 * c * c);
    const double L[3][3] = {
        { alfa * (0.5 * u * u + u * c / gm1),  alfa * (-u - c / gm1),  alfa },
        { alfa * (-u * u + 2.0 * c * c / gm1), alfa * 2.0 * u,        -2.0 * alfa },
        { alfa * (0.5 * u * u - u * c / gm1),  alfa * (-u + c / gm1),  alfa }
    };
    for (int i = 0; i < 3; ++i)
        C[i] = L[i][0] * W[0] + L[i][1] * W[1] + L[i][2] * W[2];
}

inline void from_characteristic(const double base[3], double gamma,
                         const double C[3], double W[3])
{
    const double c   = std::sqrt(gamma * base[2] / base[0]);
    const double u   = base[1];
    const double gm1 = gamma - 1.0;
    const double h   = 0.5 * u * u + c * c / gm1;
    const double R[3][3] = {
        { 1.0,       1.0,           1.0       },
        { u - c,     u,             u + c     },
        { h - u * c, 0.5 * u * u,   h + u * c }
    };
    for (int i = 0; i < 3; ++i)
        W[i] = R[i][0] * C[0] + R[i][1] * C[1] + R[i][2] * C[2];
}

// ------------------------------------------------------------- WENO5-AO(5,3) --
//
// Three third-order sub-stencils plus one fifth-order big stencil, combined
// with WENO-Z nonlinear weights, returning both the face value and the face
// slope (the GKS flux needs the slope).

struct AoWeights { double fw[4]; };

inline AoWeights ao_weights(double wn2, double wn1, double w0, double wp1, double wp2)
{
    const double d_hi = 0.85, d_lo = 0.85;
    const double eps  = 1e-8;
    const double d[4] = { (1.0 - d_hi) * (1.0 - d_lo) / 2.0,
                          (1.0 - d_hi) * d_lo,
                          (1.0 - d_hi) * (1.0 - d_lo) / 2.0,
                          d_hi };

    const double s0 = wn2 - 2.0 * wn1 + w0;
    const double s1 = wn1 - 2.0 * w0  + wp1;
    const double s2 = w0  - 2.0 * wp1 + wp2;
    double beta[4];
    beta[0] = 13.0 / 12.0 * (s0 * s0) + 0.25 * ((wn2 - 4.0 * wn1 + 3.0 * w0) * (wn2 - 4.0 * wn1 + 3.0 * w0));
    beta[1] = 13.0 / 12.0 * (s1 * s1) + 0.25 * ((wn1 - wp1) * (wn1 - wp1));
    beta[2] = 13.0 / 12.0 * (s2 * s2) + 0.25 * ((3.0 * w0 - 4.0 * wp1 + wp2) * (3.0 * w0 - 4.0 * wp1 + wp2));
    // smoothness indicator of the fifth-order stencil polynomial (WENO-AO)
    beta[3] = (1.0 / 5040.0) *
              (231153.0 * w0 * w0 + 104963.0 * wn1 * wn1 + 6908.0 * wn2 * wn2
               - 38947.0 * wn2 * wp1 + 104963.0 * wp1 * wp1
               + wn1 * (-51001.0 * wn2 + 179098.0 * wp1 - 38947.0 * wp2)
               - 3.0 * w0 * (99692.0 * wn1 - 22641.0 * wn2 + 99692.0 * wp1 - 22641.0 * wp2)
               + 8209.0 * wn2 * wp2 - 51001.0 * wp1 * wp2 + 6908.0 * wp2 * wp2);

    const double tau5 = 1.0 / 3.0 * (std::fabs(beta[3] - beta[0])
                                   + std::fabs(beta[3] - beta[1])
                                   + std::fabs(beta[3] - beta[2]));

    double alpha[4], sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double r = tau5 / (beta[k] + eps);
        alpha[k] = d[k] * (1.0 + r * r);
        sum += alpha[k];
    }
    double w[4];
    for (int k = 0; k < 4; ++k) w[k] = alpha[k] / sum;

    AoWeights out;
    out.fw[3] = w[3] / d[3];
    for (int k = 0; k < 3; ++k) out.fw[k] = w[k] - out.fw[3] * d[k];
    return out;
}

// value and slope at the RIGHT face of the central cell (x_{i+1/2})
inline void ao_right(double wn2, double wn1, double w0, double wp1, double wp2, double h,
              double& var, double& der)
{
    const AoWeights a = ao_weights(wn2, wn1, w0, wp1, wp2);
    const double p[4] = {
        (1.0 / 3.0) * wn2 - (7.0 / 6.0) * wn1 + (11.0 / 6.0) * w0,
        -(1.0 / 6.0) * wn1 + (5.0 / 6.0) * w0 + (1.0 / 3.0) * wp1,
        (1.0 / 3.0) * w0 + (5.0 / 6.0) * wp1 - (1.0 / 6.0) * wp2,
        (1.0 / 60.0) * (47.0 * w0 - 13.0 * wn1 + 2.0 * wn2 + 27.0 * wp1 - 3.0 * wp2)
    };
    const double px[4] = {
        (2.0 * w0 - 3.0 * wn1 + wn2) / h,
        (-w0 + wp1) / h,
        (-w0 + wp1) / h,
        (-15.0 * w0 + wn1 + 15.0 * wp1 - wp2) / (12.0 * h)
    };
    var = 0.0; der = 0.0;
    for (int k = 0; k < 4; ++k) { var += a.fw[k] * p[k]; der += a.fw[k] * px[k]; }
}

// value and slope at the LEFT face of the central cell (x_{i-1/2})
inline void ao_left(double wn2, double wn1, double w0, double wp1, double wp2, double h,
             double& var, double& der)
{
    const AoWeights a = ao_weights(wn2, wn1, w0, wp1, wp2);
    const double p[4] = {
        -(1.0 / 6.0) * wn2 + (5.0 / 6.0) * wn1 + (1.0 / 3.0) * w0,
        (1.0 / 3.0) * wn1 + (5.0 / 6.0) * w0 - (1.0 / 6.0) * wp1,
        (11.0 / 6.0) * w0 - (7.0 / 6.0) * wp1 + (1.0 / 3.0) * wp2,
        (1.0 / 60.0) * (47.0 * w0 + 27.0 * wn1 - 3.0 * wn2 - 13.0 * wp1 + 2.0 * wp2)
    };
    const double px[4] = {
        (w0 - wn1) / h,
        (w0 - wn1) / h,
        -(2.0 * w0 - 3.0 * wp1 + wp2) / h,
        (15.0 * w0 - 15.0 * wn1 + wn2 - wp1) / (12.0 * h)
    };
    var = 0.0; der = 0.0;
    for (int k = 0; k < 4; ++k) { var += a.fw[k] * p[k]; der += a.fw[k] * px[k]; }
}
} // namespace hgksr

#endif // HGKS_RECON_HPP
