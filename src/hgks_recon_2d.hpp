// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software: you may redistribute it and/or modify it
// under the GNU General Public License, version 3 or any later version.
// This program is distributed WITHOUT ANY WARRANTY; without even the implied
// warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
// Gas-kinetic kernel ported from gks2d-str (X. Ji, GPL-3.0, commit 0636dd0d).
// Mesh and MR operators from samurai 0.33.0 (BSD-3-Clause).
// Original kernel copyright (c) 2022 jixingxing1234 (X. Ji).

// Two-dimensional WENO5 reconstruction and characteristic transforms.
//
// The normal and tangential reconstructions use plain WENO5, with the
// reference stencils and regularisation constants. WENO5-AO would define a
// different reconstruction and is not substituted here.
//
// Contents, all transcribed line by line from gks2d-str/fvm_gks2d.cpp
// and function.cpp with the arithmetic grouping preserved:
// - conservative <-> primitive (2D, 4 components)
// - characteristic projection about a base primitive state
// - WENO5 normal reconstruction: cell -> (value, 1st der, 2nd der) at the two
// faces of the cell [ref: fvm_gks2d.cpp:1175 WENO5_left / :1259 WENO5_right]
// - WENO5 tangential reconstruction: value only, epsilon 1e-6 (the normal one
// uses 1e-8 -- that difference is in the reference and is kept)
// [ref: fvm_gks2d.cpp:1956 WENO5_left / :2017 WENO5_right]
// - the quadratic and quartic interpolants used to place line data on the
// Gauss points [ref: fvm_gks2d.cpp:1874 Polynomial_3rd, :1882 Polynomial_5th]
// - the frame rotation Local_to_Global [ref: function.cpp:281]

#ifndef HGKS_RECON_2D_HPP
#define HGKS_RECON_2D_HPP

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

namespace hgks2d {

enum class WenoType    { Z, Linear }; // WENO-Z or the linear (optimal) weights
enum class ReconVar    { Conservative, Characteristic };

// ------------------------------------------------- primitive / conservative --
// [ref: function.cpp:170 Primvar_to_convar_2D / :176 Convar_to_primvar_2D]
HGKS_KERNEL_INLINE void primvar_to_convar_2d(double convar[4], const double primvar[4], double Gamma)
{
    convar[0] = primvar[0];
    convar[1] = primvar[0] * primvar[1];
    convar[2] = primvar[0] * primvar[2];
    convar[3] = primvar[0] * (primvar[3] / primvar[0] / (Gamma - 1)
                              + 0.5 * (primvar[1] * primvar[1] + primvar[2] * primvar[2]));
}

HGKS_KERNEL_INLINE void convar_to_primvar_2d(double primvar[4], const double convar[4], double Gamma)
{
    primvar[0] = convar[0];
    primvar[1] = convar[1] / convar[0];
    primvar[2] = convar[2] / convar[0];
    primvar[3] = (Gamma - 1.0) * (convar[3] - 0.5 * convar[1] * convar[1] / convar[0]
                                            - 0.5 * convar[2] * convar[2] / convar[0]);
}

// ------------------------------------------------ characteristic projection --
// [ref: function.cpp:185 Convar_to_char / :221 Char_to_convar]
// primvar is the BASE state (rho, u, v, p): the arithmetic mean of the two
// neighbouring cells' primitive variables, exactly as the reference forms it.
HGKS_KERNEL_INLINE void convar_to_char(double character[4], const double primvar[4],
                           const double convar[4], double Gamma)
{
    const double c    = std::sqrt(Gamma * primvar[3] / primvar[0]);
    const double overc = 1.0 / c;
    const double alfa = (Gamma - 1.0) * 0.5 * overc * overc;
    const double u = primvar[1];
    const double v = primvar[2];
    double s[4][4];
    s[0][0] = 1.0 - alfa * (u * u + v * v);
    s[0][1] = 2.0 * alfa * u;
    s[0][2] = 2.0 * alfa * v;
    s[0][3] = -2.0 * alfa;
    s[1][0] = -v;   s[1][1] = 0.;   s[1][2] = 1.;   s[1][3] = 0.;
    s[2][0] = 0.5 * (-u * overc + alfa * (u * u + v * v));
    s[2][1] = 0.5 * overc - alfa * u;
    s[2][2] = -alfa * v;
    s[2][3] = alfa;
    s[3][0] = 0.5 * (u * overc + alfa * (u * u + v * v));
    s[3][1] = -0.5 * overc - alfa * u;
    s[3][2] = -alfa * v;
    s[3][3] = alfa;
    for (int i = 0; i < 4; i++) character[i] = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            character[i] = character[i] + s[i][j] * convar[j];
}

HGKS_KERNEL_INLINE void char_to_convar(double convar[4], const double primvar[4],
                           const double character[4], double Gamma)
{
    const double c    = std::sqrt(Gamma * primvar[3] / primvar[0]);
    const double u = primvar[1];
    const double v = primvar[2];
    double s[4][4];
    s[0][0] = 1.;  s[0][1] = 0.0;  s[0][2] = 1.0;    s[0][3] = 1.0;
    s[1][0] = u;   s[1][1] = 0.;   s[1][2] = u + c;  s[1][3] = u - c;
    s[2][0] = v;   s[2][1] = 1.;   s[2][2] = v;      s[2][3] = v;
    s[3][0] = 0.5 * (u * u + v * v);
    s[3][1] = v;
    s[3][2] = 0.5 * (u * u + v * v) + c * u + c * c / (Gamma - 1.0);
    s[3][3] = 0.5 * (u * u + v * v) - c * u + c * c / (Gamma - 1.0);
    for (int i = 0; i < 4; i++) {
        convar[i] = 0;
        for (int j = 0; j < 4; j++) convar[i] = convar[i] + s[i][j] * character[j];
    }
}

// ------------------------------------------------------------- frame change --
// [ref: function.cpp:281 Local_to_Global]
HGKS_KERNEL_INLINE void local_to_global_inplace(double change[4], const double normal[2])
{
    double temp[2];
    temp[0] = change[1];
    temp[1] = change[2];
    change[1] = temp[0] * normal[0] - temp[1] * normal[1];
    change[2] = temp[0] * normal[1] + temp[1] * normal[0];
}

// ------------------------------------------------ WENO5, normal direction ----
// Gives the cell's LEFT-face value (weno5_left) or RIGHT-face value
// (weno5_right) together with the first and second derivatives of the
// underlying parabola through the two face values and the cell average.
// epsilon = 1e-8 here; the tangential pair below uses 1e-6.
// [ref: fvm_gks2d.cpp:1175 / :1259]

HGKS_KERNEL_INLINE void weno5_normal_weights(WenoType wt,
                                 double wn2, double wn1, double w, double wp1, double wp2,
                                 double qleft[3], double qright[3],
                                 double omegaleft[3], double omegaright[3])
{
    double dleft[3], dright[3];

    qleft[0] = 11.0 / 6.0 * w - 7.0 / 6.0 * wp1 + 1.0 / 3.0 * wp2;
    qleft[1] = 1.0 / 3.0 * wn1 + 5.0 / 6.0 * w - 1.0 / 6.0 * wp1;
    qleft[2] = -1.0 / 6.0 * wn2 + 5.0 / 6.0 * wn1 + 1.0 / 3.0 * w;

    dleft[0] = 0.1; dleft[1] = 0.6; dleft[2] = 0.3;

    qright[0] = 1.0 / 3.0 * w + 5.0 / 6.0 * wp1 - 1.0 / 6.0 * wp2;
    qright[1] = -1.0 / 6.0 * wn1 + 5.0 / 6.0 * w + 1.0 / 3.0 * wp1;
    qright[2] = 1.0 / 3.0 * wn2 - 7.0 / 6.0 * wn1 + 11.0 / 6.0 * w;

    dright[0] = 0.3; dright[1] = 0.6; dright[2] = 0.1;

    double beta[3];
    beta[0] = 13.0 / 12.0 * std::pow((w - 2 * wp1 + wp2), 2) + 0.25 * std::pow((3 * w - 4 * wp1 + wp2), 2);
    beta[1] = 13.0 / 12.0 * std::pow((wn1 - 2 * w + wp1), 2) + 0.25 * std::pow((wn1 - wp1), 2);
    beta[2] = 13.0 / 12.0 * std::pow((wn2 - 2 * wn1 + w), 2) + 0.25 * std::pow((wn2 - 4 * wn1 + 3 * w), 2);

    const double epsilon = 1e-8;
    double alphaleft[3], alpharight[3];
    if (wt == WenoType::Z) {
        const double tau5 = std::fabs(beta[0] - beta[2]);
        for (int i = 0; i < 3; i++) {
            alphaleft [i] = dleft [i] * (1 + tau5 / (beta[i] + epsilon));
            alpharight[i] = dright[i] * (1 + tau5 / (beta[i] + epsilon));
        }
    } else { // Linear
        for (int k = 0; k < 3; k++) { alphaleft[k] = dleft[k]; alpharight[k] = dright[k]; }
    }

    const double alphal = alphaleft[0] + alphaleft[1] + alphaleft[2];
    omegaleft[0] = alphaleft[0] / alphal;
    omegaleft[1] = alphaleft[1] / alphal;
    omegaleft[2] = alphaleft[2] / alphal;

    const double alphar = alpharight[0] + alpharight[1] + alpharight[2];
    omegaright[0] = alpharight[0] / alphar;
    omegaright[1] = alpharight[1] / alphar;
    omegaright[2] = alpharight[2] / alphar;
}

HGKS_KERNEL_INLINE void weno5_normal_left(double& var, double& der1, double& der2, WenoType wt,
                              double wn2, double wn1, double w, double wp1, double wp2, double h)
{
    double qleft[3], qright[3], omegaleft[3], omegaright[3];
    weno5_normal_weights(wt, wn2, wn1, w, wp1, wp2, qleft, qright, omegaleft, omegaright);
    const double left  = omegaleft [0] * qleft [0] + omegaleft [1] * qleft [1] + omegaleft [2] * qleft [2];
    const double right = omegaright[0] * qright[0] + omegaright[1] * qright[1] + omegaright[2] * qright[2];
    var  = left;
    der2 = 6 * (left + right - 2 * w) / (h * h);
    der1 = (right - left) / h - 0.5 * h * der2;
}

HGKS_KERNEL_INLINE void weno5_normal_right(double& var, double& der1, double& der2, WenoType wt,
                               double wn2, double wn1, double w, double wp1, double wp2, double h)
{
    double qleft[3], qright[3], omegaleft[3], omegaright[3];
    weno5_normal_weights(wt, wn2, wn1, w, wp1, wp2, qleft, qright, omegaleft, omegaright);
    const double left  = omegaleft [0] * qleft [0] + omegaleft [1] * qleft [1] + omegaleft [2] * qleft [2];
    const double right = omegaright[0] * qright[0] + omegaright[1] * qright[1] + omegaright[2] * qright[2];
    var  = right;
    der2 = 6 * (left + right - 2 * w) / (h * h);
    der1 = (right - left) / h + 0.5 * h * der2;
}

// --------------------------------------------- WENO5, tangential direction ---
// Value only, epsilon = 1e-6, and the WENO-Z weights are computed only for the
// side being asked for (that is how the reference writes it).
// [ref: fvm_gks2d.cpp:1956 / :2017]

HGKS_KERNEL_INLINE void weno5_tan_left(double& var, WenoType wt,
                           double wn2, double wn1, double w, double wp1, double wp2, double /*h*/)
{
    double qleft[3], dleft[3];
    qleft[0] = 11.0 / 6.0 * w - 7.0 / 6.0 * wp1 + 1.0 / 3.0 * wp2;
    qleft[1] = 1.0 / 3.0 * wn1 + 5.0 / 6.0 * w - 1.0 / 6.0 * wp1;
    qleft[2] = -1.0 / 6.0 * wn2 + 5.0 / 6.0 * wn1 + 1.0 / 3.0 * w;
    dleft[0] = 0.1; dleft[1] = 0.6; dleft[2] = 0.3;

    double omegaleft[3];
    if (wt == WenoType::Linear) {
        omegaleft[0] = dleft[0]; omegaleft[1] = dleft[1]; omegaleft[2] = dleft[2];
    } else {
        double beta[3];
        beta[0] = 13.0 / 12.0 * std::pow((w - 2.0 * wp1 + wp2), 2) + 0.25 * std::pow((3.0 * w - 4.0 * wp1 + wp2), 2);
        beta[1] = 13.0 / 12.0 * std::pow((wn1 - 2.0 * w + wp1), 2) + 0.25 * std::pow((wn1 - wp1), 2);
        beta[2] = 13.0 / 12.0 * std::pow((wn2 - 2.0 * wn1 + w), 2) + 0.25 * std::pow((wn2 - 4.0 * wn1 + 3.0 * w), 2);
        const double epsilon = 1e-6;
        double alphaleft[3]; // WENO-Z
        const double tau5 = std::fabs(beta[0] - beta[2]);
        for (int i = 0; i < 3; i++) alphaleft[i] = dleft[i] * (1 + tau5 / (beta[i] + epsilon));
        const double alphal = alphaleft[0] + alphaleft[1] + alphaleft[2];
        omegaleft[0] = alphaleft[0] / alphal;
        omegaleft[1] = alphaleft[1] / alphal;
        omegaleft[2] = alphaleft[2] / alphal;
    }
    var = omegaleft[0] * qleft[0] + omegaleft[1] * qleft[1] + omegaleft[2] * qleft[2];
}

HGKS_KERNEL_INLINE void weno5_tan_right(double& var, WenoType wt,
                            double wn2, double wn1, double w, double wp1, double wp2, double /*h*/)
{
    double qright[3], dright[3];
    qright[0] = 1.0 / 3.0 * w + 5.0 / 6.0 * wp1 - 1.0 / 6.0 * wp2;
    qright[1] = -1.0 / 6.0 * wn1 + 5.0 / 6.0 * w + 1.0 / 3.0 * wp1;
    qright[2] = 1.0 / 3.0 * wn2 - 7.0 / 6.0 * wn1 + 11.0 / 6.0 * w;
    dright[0] = 0.3; dright[1] = 0.6; dright[2] = 0.1;

    double omegaright[3];
    if (wt == WenoType::Linear) {
        omegaright[0] = dright[0]; omegaright[1] = dright[1]; omegaright[2] = dright[2];
    } else {
        double beta[3];
        beta[0] = 13.0 / 12.0 * std::pow((w - 2.0 * wp1 + wp2), 2) + 0.25 * std::pow((3.0 * w - 4.0 * wp1 + wp2), 2);
        beta[1] = 13.0 / 12.0 * std::pow((wn1 - 2.0 * w + wp1), 2) + 0.25 * std::pow((wn1 - wp1), 2);
        beta[2] = 13.0 / 12.0 * std::pow((wn2 - 2.0 * wn1 + w), 2) + 0.25 * std::pow((wn2 - 4.0 * wn1 + 3.0 * w), 2);
        const double epsilon = 1e-6;
        double alpharight[3]; // WENO-Z
        const double tau5 = std::fabs(beta[0] - beta[2]);
        for (int i = 0; i < 3; i++) alpharight[i] = dright[i] * (1 + tau5 / (beta[i] + epsilon));
        const double alphar = alpharight[0] + alpharight[1] + alpharight[2];
        omegaright[0] = alpharight[0] / alphar;
        omegaright[1] = alpharight[1] / alphar;
        omegaright[2] = alpharight[2] / alphar;
    }
    var = omegaright[0] * qright[0] + omegaright[1] * qright[1] + omegaright[2] * qright[2];
}

// ------------------------------------------- polynomials on the Gauss points --
// [ref: fvm_gks2d.cpp:1874 / :1882 / :1890 / :1912 / :1946 / :1950]

// quadratic through the two endpoint values pn1, pp1 and the line average w0
HGKS_KERNEL_INLINE void polynomial_3rd(double coefficent[3], double pn1, double w0, double pp1, double h)
{
    coefficent[0] = (1.0 / 4.0) * (-pn1 - pp1 + 6.0 * w0);
    coefficent[1] = -(pn1 - pp1) / h;
    coefficent[2] = (3 * (pn1 + pp1 - 2 * w0)) / (h * h);
}

HGKS_KERNEL_INLINE double value_polynomial_3rd(double x, const double c[3])
{
    return c[0] + c[1] * x + c[2] * x * x;
}

HGKS_KERNEL_INLINE double der1_polynomial_3rd(double x, const double c[3])
{
    return c[1] + 2 * c[2] * x;
}

// quartic through five line averages
HGKS_KERNEL_INLINE void polynomial_5th(double coefficent[5],
                           double wn2, double wn1, double w0, double wp1, double wp2, double h)
{
    coefficent[0] = 1.0 / 1920.0 * (2134 * w0 - 116 * (wn1 + wp1) + 9 * (wn2 + wp2));
    coefficent[1] = 1.0 / h * (-5.0 / 48.0 * (wp2 - wn2) + 17.0 / 24.0 * (wp1 - wn1));
    coefficent[2] = 1.0 / 16.0 / h / h * (12 * (wp1 + wn1) - (wp2 + wn2) - 22 * w0);
    coefficent[3] = 1.0 / 12.0 / h / h / h * ((wp2 - wn2) - 2 * (wp1 - wn1));
    coefficent[4] = 1.0 / 24.0 / h / h / h / h * ((wp2 + wn2) - 4 * (wp1 + wn1) + 6 * w0);
}

HGKS_KERNEL_INLINE double value_polynomial_5(double x0, const double c[5])
{
    return c[0] + x0 * (c[1] + x0 * (c[2] + x0 * (c[3] + c[4] * x0)));
}

HGKS_KERNEL_INLINE double der1_polynomial_5(double x0, const double c[5])
{
    return c[1] + x0 * (2.0 * c[2] + x0 * (3.0 * c[3] + 4.0 * c[4] * x0));
}

} // namespace hgks2d

#endif // HGKS_RECON_2D_HPP
