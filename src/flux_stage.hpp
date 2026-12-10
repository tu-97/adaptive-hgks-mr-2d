// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Fluxes and the stage update.
//
// WENO5 normal/tangential reconstruction [ref: gks2d-str fvm_gks2d.cpp] or the
// second-order van Leer reconstruction of the same code (Config::order = 2),
// gas-kinetic interface flux at each face Gauss point (gks_kernels_2d.hpp),
// and one_stage, which evaluates and stores the face fluxes of every leaf,
// applies the coarse/fine correction and updates the leaves (S2O4: two stages,
// S1O2: one). The time step follows the reference Get_CFL (dtx_update).

#pragma once

#include "positivity.hpp"

namespace
{
// ------------------------------------------------------------ face storage --

struct Point2
{
    double convar[4];
    double der1x[4]; // derivative along the face normal
    double der1y[4]; // derivative along the face tangent
    bool   reduce;
};

struct Recon2
{
    Point2 left, center, right;
};

struct Face
{
    Recon2 line;
    Recon2 gauss[NGAUSS_MAX];
    double gx[NGAUSS_MAX]; // Gauss-point offsets along the face
};

// Trigger counts of the reference code's order-reduce (positivity) fallback;
// incremented only inside the fallback branch, never read by the scheme.
// normal : weno_normal_pair -- a cell's reconstructed face state (either side,
//          one direction, one stage) had lambda <= 0 or NaN, so BOTH sides of
//          that cell fall back to the cell average with zero slope;
// tang   : weno5_tangential_side -- a face Gauss-point state had lambda <= 0,
//          replaced by the face-line state;
// center : center_5th_multi -- the same for the equilibrium state (only on
//          the !center_from_flux path).
static std::atomic<unsigned long long> g_red_normal{0}, g_red_tang{0}, g_red_center{0};
// The fallback also acts on a state with non-positive density or internal
// energy: lambda = (K+2)/4 rho/(E - rho|u|^2/2) stays positive when both are
// negative, so the reference lambda test (fvm_gks2d.cpp:4407) alone would let
// that state through. g_red_rhop counts these extra triggers.
static std::atomic<unsigned long long> g_red_rhop{0};
inline bool order_reduce_2d(const double convar[4], double K_dof)
{
    if (gks2d::order_reduce_by_lambda_2d(convar, K_dof))
    {
        return true;
    }
    const double u    = convar[1] / convar[0];
    const double v    = convar[2] / convar[0];
    const double eint = convar[3] - 0.5 * convar[0] * (u * u + v * v);
    if (convar[0] > 0.0 && eint > 0.0)
    {
        return false;
    }
    g_red_rhop.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// ------------------------------------------- helpers of the uniform solver --

// [ref: fvm_gks2d.cpp:546 YchangetoX] (u,v) -> (v,-u)
inline void ychange_to_x(double t[4], const double f[4])
{
    t[0] = f[0];
    t[1] = f[2];
    t[2] = -f[1];
    t[3] = f[3];
}

// [ref: function.cpp:296 Dtx]
double dtx_update(double dtx, double dx, double CFL, double density, double u, double v, double pressure, const gks2d::GasModel2d& gas)
{
    const double tmp = std::sqrt(u * u + v * v) + std::sqrt(gas.gamma * pressure / density);
    if (tmp > CFL * dx / dtx)
    {
        dtx = CFL * dx / tmp;
    }
    if (gas.tau_type == gks2d::TauType::NS && gas.mu > 0 && dtx > 0.25 * CFL * dx * dx / gas.mu)
    {
        dtx = 0.25 * CFL * dx * dx / gas.mu;
    }
    return dtx;
}

// [ref: fvm_gks2d.cpp:1061 WENO]  -- whole-cell reconstruction, whole-cell
// order-reduce protection. Transcribed verbatim.
void weno_normal_pair(const Config& c,
                      Point2&       L,
                      Point2&       R,
                      const double* wn2,
                      const double* wn1,
                      const double* w,
                      const double* wp1,
                      const double* wp2,
                      double        h)
{
    double ren2[4], ren1[4], re0[4], rep1[4], rep2[4];
    double var[4], der1[4], der2[4];
    double base_left[4], base_right[4];
    double wn1_primvar[4], w_primvar[4], wp1_primvar[4];
    hgks2d::convar_to_primvar_2d(wn1_primvar, wn1, c.gas.gamma);
    hgks2d::convar_to_primvar_2d(w_primvar, w, c.gas.gamma);
    hgks2d::convar_to_primvar_2d(wp1_primvar, wp1, c.gas.gamma);
    for (int i = 0; i < 4; i++)
    {
        base_left[i]  = 0.5 * (wn1_primvar[i] + w_primvar[i]);
        base_right[i] = 0.5 * (wp1_primvar[i] + w_primvar[i]);
    }

    // ---- cell-left face
    if (c.rvar == ReconVar::Conservative)
    {
        for (int i = 0; i < 4; i++)
        {
            ren2[i] = wn2[i];
            ren1[i] = wn1[i];
            re0[i]  = w[i];
            rep1[i] = wp1[i];
            rep2[i] = wp2[i];
        }
    }
    else
    {
        hgks2d::convar_to_char(ren2, base_left, wn2, c.gas.gamma);
        hgks2d::convar_to_char(ren1, base_left, wn1, c.gas.gamma);
        hgks2d::convar_to_char(re0, base_left, w, c.gas.gamma);
        hgks2d::convar_to_char(rep1, base_left, wp1, c.gas.gamma);
        hgks2d::convar_to_char(rep2, base_left, wp2, c.gas.gamma);
    }
    for (int i = 0; i < 4; i++)
    {
        hgks2d::weno5_normal_left(var[i], der1[i], der2[i], c.weno, ren2[i], ren1[i], re0[i], rep1[i], rep2[i], h);
    }
    if (c.rvar == ReconVar::Conservative)
    {
        for (int i = 0; i < 4; i++)
        {
            L.convar[i] = var[i];
            L.der1x[i]  = der1[i];
        }
    }
    else
    {
        hgks2d::char_to_convar(L.convar, base_left, var, c.gas.gamma);
        hgks2d::char_to_convar(L.der1x, base_left, der1, c.gas.gamma);
    }

    // ---- cell-right face
    if (c.rvar == ReconVar::Conservative)
    {
        for (int i = 0; i < 4; i++)
        {
            ren2[i] = wn2[i];
            ren1[i] = wn1[i];
            re0[i]  = w[i];
            rep1[i] = wp1[i];
            rep2[i] = wp2[i];
        }
    }
    else
    {
        hgks2d::convar_to_char(ren2, base_right, wn2, c.gas.gamma);
        hgks2d::convar_to_char(ren1, base_right, wn1, c.gas.gamma);
        hgks2d::convar_to_char(re0, base_right, w, c.gas.gamma);
        hgks2d::convar_to_char(rep1, base_right, wp1, c.gas.gamma);
        hgks2d::convar_to_char(rep2, base_right, wp2, c.gas.gamma);
    }
    for (int i = 0; i < 4; i++)
    {
        hgks2d::weno5_normal_right(var[i], der1[i], der2[i], c.weno, ren2[i], ren1[i], re0[i], rep1[i], rep2[i], h);
    }
    if (c.rvar == ReconVar::Conservative)
    {
        for (int i = 0; i < 4; i++)
        {
            R.convar[i] = var[i];
            R.der1x[i]  = der1[i];
        }
    }
    else
    {
        hgks2d::char_to_convar(R.convar, base_right, var, c.gas.gamma);
        hgks2d::char_to_convar(R.der1x, base_right, der1, c.gas.gamma);
    }

    // ---- order-reduce protection: WHOLE CELL, exactly as the reference
    R.reduce = order_reduce_2d(R.convar, c.gas.K_dof);
    L.reduce = order_reduce_2d(L.convar, c.gas.K_dof);

    if (L.reduce || R.reduce)
    {
        g_red_normal.fetch_add(1, std::memory_order_relaxed);
        for (int m = 0; m < 4; m++)
        {
            R.convar[m] = w[m];
            L.convar[m] = w[m];
            R.der1x[m]  = 0.0;
            L.der1x[m]  = 0.0;
        }
    }
}

// [ref: fvm_gks2d.cpp:2077 WENO5_tangential(Recon2d)] transcribed verbatim
void weno5_tangential_side(const Config& c,
                           Face&         f,
                           bool          left_side,
                           const Recon2& wn2,
                           const Recon2& wn1,
                           const Recon2& w0,
                           const Recon2& wp1,
                           const Recon2& wp2,
                           double        h)
{
    const Point2& Pn2 = left_side ? wn2.left : wn2.right;
    const Point2& Pn1 = left_side ? wn1.left : wn1.right;
    const Point2& P0  = left_side ? w0.left : w0.right;
    const Point2& Pp1 = left_side ? wp1.left : wp1.right;
    const Point2& Pp2 = left_side ? wp2.left : wp2.right;

    double left[4], right[4], coe[3];

    // ---- the state itself (reconstruction_variable applies here)
    {
        double ren2[4], ren1[4], re0[4], rep1[4], rep2[4], var[4];
        double base_left[4], base_right[4];
        double a[4], b[4], d[4];
        hgks2d::convar_to_primvar_2d(a, Pn1.convar, c.gas.gamma);
        hgks2d::convar_to_primvar_2d(b, P0.convar, c.gas.gamma);
        hgks2d::convar_to_primvar_2d(d, Pp1.convar, c.gas.gamma);
        for (int i = 0; i < 4; i++)
        {
            base_left[i]  = 0.5 * (a[i] + b[i]);
            base_right[i] = 0.5 * (d[i] + b[i]);
        }
        if (c.rvar == ReconVar::Conservative)
        {
            for (int i = 0; i < 4; i++)
            {
                ren2[i] = Pn2.convar[i];
                ren1[i] = Pn1.convar[i];
                re0[i]  = P0.convar[i];
                rep1[i] = Pp1.convar[i];
                rep2[i] = Pp2.convar[i];
            }
        }
        else
        {
            hgks2d::convar_to_char(ren2, base_left, Pn2.convar, c.gas.gamma);
            hgks2d::convar_to_char(ren1, base_left, Pn1.convar, c.gas.gamma);
            hgks2d::convar_to_char(re0, base_left, P0.convar, c.gas.gamma);
            hgks2d::convar_to_char(rep1, base_left, Pp1.convar, c.gas.gamma);
            hgks2d::convar_to_char(rep2, base_left, Pp2.convar, c.gas.gamma);
        }
        for (int i = 0; i < 4; i++)
        {
            hgks2d::weno5_tan_left(var[i], c.weno, ren2[i], ren1[i], re0[i], rep1[i], rep2[i], h);
        }
        if (c.rvar == ReconVar::Conservative)
        {
            for (int i = 0; i < 4; i++)
            {
                left[i] = var[i];
            }
        }
        else
        {
            hgks2d::char_to_convar(left, base_left, var, c.gas.gamma);
        }

        if (c.rvar == ReconVar::Conservative)
        {
            for (int i = 0; i < 4; i++)
            {
                ren2[i] = Pn2.convar[i];
                ren1[i] = Pn1.convar[i];
                re0[i]  = P0.convar[i];
                rep1[i] = Pp1.convar[i];
                rep2[i] = Pp2.convar[i];
            }
        }
        else
        {
            hgks2d::convar_to_char(ren2, base_right, Pn2.convar, c.gas.gamma);
            hgks2d::convar_to_char(ren1, base_right, Pn1.convar, c.gas.gamma);
            hgks2d::convar_to_char(re0, base_right, P0.convar, c.gas.gamma);
            hgks2d::convar_to_char(rep1, base_right, Pp1.convar, c.gas.gamma);
            hgks2d::convar_to_char(rep2, base_right, Pp2.convar, c.gas.gamma);
        }
        for (int i = 0; i < 4; i++)
        {
            hgks2d::weno5_tan_right(var[i], c.weno, ren2[i], ren1[i], re0[i], rep1[i], rep2[i], h);
        }
        if (c.rvar == ReconVar::Conservative)
        {
            for (int i = 0; i < 4; i++)
            {
                right[i] = var[i];
            }
        }
        else
        {
            hgks2d::char_to_convar(right, base_right, var, c.gas.gamma);
        }
    }

    for (int var = 0; var < 4; var++)
    {
        hgks2d::polynomial_3rd(coe, left[var], P0.convar[var], right[var], h);
        for (int g = 0; g < c.gausspoint; g++)
        {
            Point2& dst     = left_side ? f.gauss[g].left : f.gauss[g].right;
            dst.convar[var] = hgks2d::value_polynomial_3rd(f.gx[g], coe);
            dst.der1y[var]  = hgks2d::der1_polynomial_3rd(f.gx[g], coe);
        }
    }

    // ---- the normal derivative (always on conservative variables)
    for (int i = 0; i < 4; i++)
    {
        hgks2d::weno5_tan_left(left[i], c.weno, Pn2.der1x[i], Pn1.der1x[i], P0.der1x[i], Pp1.der1x[i], Pp2.der1x[i], h);
    }
    for (int i = 0; i < 4; i++)
    {
        hgks2d::weno5_tan_right(right[i], c.weno, Pn2.der1x[i], Pn1.der1x[i], P0.der1x[i], Pp1.der1x[i], Pp2.der1x[i], h);
    }
    for (int var = 0; var < 4; var++)
    {
        hgks2d::polynomial_3rd(coe, left[var], P0.der1x[var], right[var], h);
        for (int g = 0; g < c.gausspoint; g++)
        {
            Point2& dst    = left_side ? f.gauss[g].left : f.gauss[g].right;
            dst.der1x[var] = hgks2d::value_polynomial_3rd(f.gx[g], coe);
        }
    }

    for (int g = 0; g < c.gausspoint; g++)
    {
        Point2& dst = left_side ? f.gauss[g].left : f.gauss[g].right;
        dst.reduce  = order_reduce_2d(dst.convar, c.gas.K_dof);

        if (dst.reduce)
        {
            g_red_tang.fetch_add(1, std::memory_order_relaxed);
            for (int var = 0; var < 4; var++)
            {
                dst.convar[var] = P0.convar[var];
                dst.der1x[var]  = P0.der1x[var];
                dst.der1y[var]  = 0.0;
            }
        }
    }
}

void weno5_tangential(const Config& c,
                      Face&         f,
                      const Recon2& wn2,
                      const Recon2& wn1,
                      const Recon2& w0,
                      const Recon2& wp1,
                      const Recon2& wp2,
                      double        h)
{
    weno5_tangential_side(c, f, true, wn2, wn1, w0, wp1, wp2, h);
    weno5_tangential_side(c, f, false, wn2, wn1, w0, wp1, wp2, h);
}

// [ref: fvm_gks2d.cpp:2997 Center_5th_normal], on the face's line
// reconstruction instead of the whole Face object (same arithmetic).
void center_5th_normal_face(const Config& c, Recon2& line, const double wn1[4], const double w[4], const double wp1[4], const double wp2[4], double h)
{
    gks2d::center_collision_line_2d(line.left.convar, line.right.convar, c.gas, line.center.convar);

    for (int var = 0; var < 4; var++)
    {
        line.center.der1x[var] = (-1.0 / 12.0 * (wp2[var] - wn1[var]) + 1.25 * (wp1[var] - w[var])) / h;
    }

    if (line.left.reduce || line.right.reduce)
    {
        for (int var = 0; var < 4; var++)
        {
            line.center.der1x[var] = (wp1[var] - w[var]) / h;
        }
    }
}

// [ref: fvm_gks2d.cpp:3241 Center_5th_Multi] transcribed verbatim
void center_5th_multi(const Config& c,
                      Face&         f,
                      const Recon2& wn2,
                      const Recon2& wn1,
                      const Recon2& w0,
                      const Recon2& wp1,
                      const Recon2& wp2,
                      double        h)
{
    for (int var = 0; var < 4; var++)
    {
        double coe[5];
        hgks2d::polynomial_5th(coe, wn2.center.convar[var], wn1.center.convar[var], w0.center.convar[var], wp1.center.convar[var], wp2.center.convar[var], h);
        for (int g = 0; g < c.gausspoint; g++)
        {
            f.gauss[g].center.convar[var] = hgks2d::value_polynomial_5(f.gx[g], coe);
            f.gauss[g].center.der1y[var]  = hgks2d::der1_polynomial_5(f.gx[g], coe);
        }
        hgks2d::polynomial_5th(coe, wn2.center.der1x[var], wn1.center.der1x[var], w0.center.der1x[var], wp1.center.der1x[var], wp2.center.der1x[var], h);
        for (int g = 0; g < c.gausspoint; g++)
        {
            f.gauss[g].center.der1x[var] = hgks2d::value_polynomial_5(f.gx[g], coe);
        }
    }

    for (int g = 0; g < c.gausspoint; g++)
    {
        f.gauss[g].center.reduce = order_reduce_2d(f.gauss[g].center.convar, c.gas.K_dof);
        if (f.gauss[g].center.reduce)
        {
            g_red_center.fetch_add(1, std::memory_order_relaxed);
            for (int m = 0; m < 4; m++)
            {
                f.gauss[g].center.convar[m] = w0.center.convar[m];
                f.gauss[g].center.der1x[m]  = w0.center.der1x[m];
                f.gauss[g].center.der1y[m]  = 0.0;
            }
        }
    }
}

// [ref: fvm_gks2d.cpp:3276 Center_3rd_Multi] transcribed verbatim
void center_3rd_multi(const Config& c, Point2& gauss, double gx, const Point2& wn1, const Point2& w0, const Point2& wp1, double h)
{
    for (int var = 0; var < 4; var++)
    {
        double coe[3];
        coe[0]            = w0.convar[var];
        coe[1]            = 1.0 / 2.0 / h * (wp1.convar[var] - wn1.convar[var]);
        coe[2]            = 1.0 / 2.0 / h / h * ((wp1.convar[var] + wn1.convar[var]) - 2 * w0.convar[var]);
        gauss.convar[var] = hgks2d::value_polynomial_3rd(gx, coe);
        gauss.der1y[var]  = hgks2d::der1_polynomial_3rd(gx, coe);
        coe[0]            = w0.der1x[var];
        coe[1]            = 1.0 / 2.0 / h * (wp1.der1x[var] - wn1.der1x[var]);
        coe[2]            = 1.0 / 2.0 / h / h * ((wp1.der1x[var] + wn1.der1x[var]) - 2 * w0.der1x[var]);
        gauss.der1x[var]  = hgks2d::value_polynomial_3rd(gx, coe);
    }
    gauss.reduce = order_reduce_2d(gauss.convar, c.gas.K_dof);

    if (gauss.reduce)
    {
        for (int m = 0; m < 4; m++)
        {
            gauss.convar[m] = w0.convar[m];
            gauss.der1x[m]  = w0.der1x[m];
            gauss.der1y[m]  = 0.0;
        }
    }
}

void face_to_state(const Recon2& r, gks2d::FaceState2d& s)
{
    for (int v = 0; v < 4; v++)
    {
        s.wl[v]   = r.left.convar[v];
        s.wr[v]   = r.right.convar[v];
        s.dwlx[v] = r.left.der1x[v];
        s.dwrx[v] = r.right.der1x[v];
        s.dwly[v] = r.left.der1y[v];
        s.dwry[v] = r.right.der1y[v];
        s.w0[v]   = r.center.convar[v];
        s.dw0x[v] = r.center.der1x[v];
        s.dw0y[v] = r.center.der1y[v];
    }
}

// ------------------------------------------------- second-order GKS (order 2) --
// The second-order setting of gks2d-str (boundary_layer.cpp, cylinder.cpp):
// cell reconstruction Vanleer_normal / Vanleer_tangent, one Gauss point, centre
// state Center_3rd_normal / Center_3rd_tangent, flux GKS2D_smooth, S1O2_2D.
// The reference drivers set block.uniform = false, so these are its
// non-uniform branches; on a Cartesian face their rotations are the identity
// (x faces) or YchangetoX (y faces), as for WENO5. slope_limiter = none
// (Config::central_slope, template parameter Central) replaces the van Leer
// slope by the central slope (s+ + s-)/2 in the normal and the tangential
// reconstruction: the counterpart of the linear WENO weights HGKS uses in
// smooth flow, not an option of the reference.

// [ref: fvm_gks2d.cpp:895 Vanleer_non_uniform] the two face states of one cell
// from one slope (the reference's left and right passes are identical on a
// Cartesian cell). Order reduce: the state falls back to the cell average, the
// slope is kept.
template <bool Central>
void vanleer_normal_pair(const Config& c, Point2& L, Point2& R, const double* wn1, const double* w, const double* wp1, double h)
{
    double splus[4], sminus[4];
    for (int i = 0; i < 4; i++)
    {
        splus[i]  = (wp1[i] - w[i]) / h;
        sminus[i] = (w[i] - wn1[i]) / h;
    }
    for (int i = 0; i < 4; i++)
    {
        if (Central)
        {
            L.der1x[i] = 0.5 * (splus[i] + sminus[i]);
        }
        else if ((splus[i] * sminus[i]) > 0)
        {
            L.der1x[i] = 2 * splus[i] * sminus[i] / (splus[i] + sminus[i]);
        }
        else
        {
            L.der1x[i] = 0.0;
        }
        L.convar[i] = w[i] - 0.5 * h * L.der1x[i];
        R.der1x[i]  = L.der1x[i];
        R.convar[i] = w[i] + 0.5 * h * R.der1x[i];
    }
    L.reduce = order_reduce_2d(L.convar, c.gas.K_dof);
    R.reduce = order_reduce_2d(R.convar, c.gas.K_dof);
    if (L.reduce)
    {
        g_red_normal.fetch_add(1, std::memory_order_relaxed);
        for (int m = 0; m < 4; m++)
        {
            L.convar[m] = w[m];
        }
    }
    if (R.reduce)
    {
        g_red_normal.fetch_add(1, std::memory_order_relaxed);
        for (int m = 0; m < 4; m++)
        {
            R.convar[m] = w[m];
        }
    }
}

// [ref: fvm_gks2d.cpp:2829 Center_3rd_normal, :2876 Center_3rd_Splitting]
// equilibrium state of the face line by collision of its two line states,
// normal slope (wp1 - w)/h (w on the low side of the face, wp1 on the high side)
void center_3rd_normal_face(const Config& c, Recon2& line, const double w[4], const double wp1[4], double h)
{
    gks2d::center_collision_line_2d(line.left.convar, line.right.convar, c.gas, line.center.convar);
    for (int var = 0; var < 4; var++)
    {
        line.center.der1x[var] = (wp1[var] - w[var]) / h;
    }
}

// [ref: fvm_gks2d.cpp:1672 Vanleer_tangential] value and slope along the face
template <bool Central>
inline void vanleer_tangential_coe(double coe[2], double wn1, double w0, double wp1, double h)
{
    if (Central)
    {
        coe[0] = w0;
        coe[1] = 0.5 * ((w0 - wn1) / h + (wp1 - w0) / h);
    }
    else if ((w0 - wn1) * (wp1 - w0) > 0)
    {
        double slope_left  = (w0 - wn1) / h;
        double slope_right = (wp1 - w0) / h;
        coe[1]             = 2 * slope_left * slope_right / (slope_left + slope_right);
        coe[0]             = w0;
    }
    else
    {
        coe[0] = w0;
        coe[1] = 0.0;
    }
}

// [ref: fvm_gks2d.cpp:1645 Vanleer(Point2d&, wn1, w0, wp1, h)] the state at one
// Gauss point (offset gx along the face) from the line states of the face and
// its two tangential neighbours; order reduce -> the face's line state.
template <bool Central>
void vanleer_tangential_point(const Config& c, Point2& gauss, double gx, const Point2& wn1, const Point2& w0, const Point2& wp1, double h)
{
    for (int var = 0; var < 4; var++)
    {
        double coe[2];
        vanleer_tangential_coe<Central>(coe, wn1.convar[var], w0.convar[var], wp1.convar[var], h);
        gauss.convar[var] = coe[0] + gx * coe[1];
        gauss.der1y[var]  = coe[1];

        vanleer_tangential_coe<Central>(coe, wn1.der1x[var], w0.der1x[var], wp1.der1x[var], h);
        gauss.der1x[var] = coe[0] + gx * coe[1];
    }
    gauss.reduce = order_reduce_2d(gauss.convar, c.gas.K_dof);
    if (gauss.reduce)
    {
        g_red_tang.fetch_add(1, std::memory_order_relaxed);
        for (int m = 0; m < 4; ++m)
        {
            gauss.convar[m] = w0.convar[m];
            gauss.der1x[m]  = w0.der1x[m];
            gauss.der1y[m]  = 0.0;
        }
    }
}

// [ref: fvm_gks2d.cpp:1559 Vanleer_tangent] both sides of one face; neighbours
// in the reference order (x face: j-1, j, j+1; y face: x+1, x, x-1)
template <bool Central>
void vanleer_tangential(const Config& c, Face& f, const Recon2& wn1, const Recon2& w0, const Recon2& wp1, double h)
{
    for (int g = 0; g < c.gausspoint; ++g)
    {
        vanleer_tangential_point<Central>(c, f.gauss[g].left, f.gx[g], wn1.left, w0.left, wp1.left, h);
        vanleer_tangential_point<Central>(c, f.gauss[g].right, f.gx[g], wn1.right, w0.right, wp1.right, h);
    }
}

// The rows j-2 .. j+2 of a work item (rows RAD-2 .. RAD+2 of one_stage's
// footprint): (k, x) = the state at row j - 2 + k, column x clamped to the row,
// the same cell as one_stage's qat(RAD - 2 + k, x).
struct Rows5
{
    const double* q;
    long long     index[5], lo[5], hi[5];
    const double* operator()(int k, long long x) const
    {
        const long long xc = std::min(std::max(x, lo[k]), hi[k]);
        return q + static_cast<std::size_t>(index[k] + xc) * NC;
    }
};

// Pass A of one row of leaves [x0, iend) at row j with the second-order GKS:
// the same rows, face slots and flux register as the HGKS path of one_stage.
template <bool Central>
void gks2_row_slopes(const Config& c, const Rows5 q5, long long x0, long long iend, double h, double dt, int stage, long long cbase,
                     FluxReg& FR, std::vector<Recon2>& xline, std::vector<Recon2>& yline)
{
    auto qat = [&](int k, long long x) { return q5(k - (RAD - 2), x); };
    const long long n  = iend - x0;
    const int       ng = c.gausspoint;
    auto store = [&](long long cell, int slot, int g, const gks2d::FaceFlux2d& ff)
    {
        double* pf  = FR.at(static_cast<std::size_t>(cell), slot, stage, g, 0);
        double* pft = FR.at(static_cast<std::size_t>(cell), slot, stage, g, 1);
        for (std::size_t v = 0; v < NC; ++v)
        {
            pf[v]  = ff.f[v];
            pft[v] = ff.f_t[v];
        }
    };

    // ---- x faces: line states on rows j-1, j, j+1 (xline rows 0, 1, 2)
    const std::size_t nxf = static_cast<std::size_t>(n + 3); // face columns x0-1 .. iend+1
    xline.assign(3 * nxf, Recon2());
    for (int r = 0; r < 3; ++r)
    {
        const int krow = RAD - 1 + r;
        Recon2*   XL   = &xline[static_cast<std::size_t>(r) * nxf];
        for (long long cx = x0 - 1; cx <= iend; ++cx)
        {
            const std::size_t m = static_cast<std::size_t>(cx - (x0 - 1));
            vanleer_normal_pair<Central>(c, XL[m].right, XL[m + 1].left, qat(krow, cx - 1), qat(krow, cx), qat(krow, cx + 1), h);
        }
        for (long long f = x0; f <= iend; ++f)
        {
            const std::size_t m = static_cast<std::size_t>(f - (x0 - 1));
            center_3rd_normal_face(c, XL[m], qat(krow, f - 1), qat(krow, f), h);
        }
    }
    for (long long f = x0; f <= iend; ++f)
    {
        const std::size_t m = static_cast<std::size_t>(f - (x0 - 1));
        Face              F{};
        for (int g = 0; g < ng; ++g)
        {
            F.gx[g] = c.gauss_loc[g] * h / 2.0;
        }
        vanleer_tangential<Central>(c, F, xline[0 * nxf + m], xline[1 * nxf + m], xline[2 * nxf + m], h);
        for (int g = 0; g < ng; ++g)
        {
            // [ref: fvm_gks2d.cpp:3276 Center_3rd_Multi] through Center_3rd_tangent
            center_3rd_multi(c, F.gauss[g].center, F.gx[g], xline[0 * nxf + m].center, xline[1 * nxf + m].center, xline[2 * nxf + m].center, h);
        }
        for (int g = 0; g < ng; ++g)
        {
            gks2d::FaceState2d s;
            face_to_state(F.gauss[g], s);
            const gks2d::FaceFlux2d ff = gks2d::face_flux_2d_smooth(s, dt, c.gas);
            if (f < iend)
            {
                store(cbase + f, SLOT_XLO, g, ff);
            }
            if (f > x0)
            {
                store(cbase + f - 1, SLOT_XHI, g, ff);
            }
        }
    }

    // ---- y faces: face rows j-1 (scratch), j, j+1, j+2 (scratch) = yline rows 0..3, columns x0-1 .. iend
    const std::size_t nyc = static_cast<std::size_t>(n + 2);
    yline.assign(4 * nyc, Recon2());
    for (long long x = x0 - 1; x <= iend; ++x)
    {
        const std::size_t m = static_cast<std::size_t>(x - (x0 - 1));
        for (int cy = -1; cy <= 1; ++cy)
        {
            const int krow = RAD + cy;
            double    t[3][4];
            for (int s = 0; s < 3; ++s)
            {
                ychange_to_x(t[s], qat(krow - 1 + s, x));
            }
            const std::size_t rr = static_cast<std::size_t>(cy + 1);
            vanleer_normal_pair<Central>(c, yline[rr * nyc + m].right, yline[(rr + 1) * nyc + m].left, t[0], t[1], t[2], h);
        }
        for (int fr = 0; fr < 2; ++fr)
        {
            const std::size_t rr   = static_cast<std::size_t>(fr + 1);
            const int         krow = RAD + fr;
            double            tw[4], twp1[4];
            ychange_to_x(tw, qat(krow - 1, x));
            ychange_to_x(twp1, qat(krow, x));
            center_3rd_normal_face(c, yline[rr * nyc + m], tw, twp1, h);
        }
    }
    for (int fr = 0; fr < 2; ++fr)
    {
        const std::size_t rr = static_cast<std::size_t>(fr + 1);
        Recon2*           YL = &yline[rr * nyc];
        for (long long x = x0; x < iend; ++x)
        {
            const std::size_t m = static_cast<std::size_t>(x - (x0 - 1));
            Face              F{};
            for (int g = 0; g < ng; ++g)
            {
                F.gx[g] = c.gauss_loc[g] * h / 2.0;
            }
            // the face-local tangent axis of a y face is -x: neighbours in DECREASING x, as the reference
            vanleer_tangential<Central>(c, F, YL[m + 1], YL[m], YL[m - 1], h);
            for (int g = 0; g < ng; ++g)
            {
                center_3rd_multi(c, F.gauss[g].center, F.gx[g], YL[m + 1].center, YL[m].center, YL[m - 1].center, h);
            }
            for (int g = 0; g < ng; ++g)
            {
                gks2d::FaceState2d s;
                face_to_state(F.gauss[g], s);
                const gks2d::FaceFlux2d ff = gks2d::face_flux_2d_smooth(s, dt, c.gas);
                store(cbase + x, (fr == 0) ? SLOT_YLO : SLOT_YHI, g, ff);
            }
        }
    }
}

// the slope rule is chosen once per row, so no face tests it; kept out of line
// so that the HGKS path of one_stage compiles as without this option
[[gnu::noinline]] void gks2_row(const Config& c, const Rows5& q5, long long x0, long long iend, double h, double dt, int stage,
                                long long cbase, FluxReg& FR, std::vector<Recon2>& xline, std::vector<Recon2>& yline)
{
    if (c.central_slope)
    {
        gks2_row_slopes<true>(c, q5, x0, iend, h, dt, stage, cbase, FR, xline, yline);
    }
    else
    {
        gks2_row_slopes<false>(c, q5, x0, iend, h, dt, stage, cbase, FR, xline, yline);
    }
}

// ----------------------------------------------------------------- one stage --
// Pass A (OpenMP over rows of leaves): the WENO reconstruction (order 2: van
// Leer, gks2_row) of every face of the row and the gas-kinetic flux f, f_t at
// each Gauss point, stored in FR for both neighbouring leaves. Then the MPI
// exchange of fine fluxes needed by cross-rank coarse/fine faces, pass B
// (apply_reflux, Sect. 2.6) and pass C: each leaf is updated from the
// step's initial state W^n (q_old) with the stage's time-integrated flux; bacc
// collects what leaves through the physical boundary (conservation check). S2O4: stage 0 gives W* = W(t + dt/2), stage 1
// W^{n+1}; S1O2: the one stage gives W^{n+1}.
struct WorkItem
{
    std::size_t level;
    long long   istart, iend, j;
};

template <class Field>
void one_stage(Field&                         q,
               const std::vector<double>&     q_old,
               FluxReg&                       FR,
               int                            stage,
               double                         dt,
               const Config&                  c,
               StageDiag&                     D,
               const std::vector<RefluxFace>& RF,
               double*                        bacc,
               const std::function<void(int)>* flux_exchange = nullptr,
               const PPFCtx*                  ppf           = nullptr)
{
    using mesh_t     = typename Field::mesh_t;
    using mesh_id_t  = typename mesh_t::mesh_id_t;
    using interval_t = typename mesh_t::interval_t;
    using coord_t    = typename interval_t::value_t;

    const auto&   mesh = q.mesh();
    const double* qd   = q.data();
    double*       qw   = q.data();
    const int     ng   = c.gausspoint;

    std::vector<WorkItem> W;
    W.reserve(1024);
    samurai::for_each_interval(mesh[mesh_id_t::cells],
                               [&](std::size_t level, const auto& i, const auto& index)
                               {
                                   W.push_back({level,
                                                static_cast<long long>(i.start),
                                                static_cast<long long>(i.end),
                                                static_cast<long long>(index[0])});
                               });

    auto find_row = [&](std::size_t level, coord_t i0, coord_t jj) -> const interval_t*
    {
        const auto& lca = mesh[mesh_id_t::reference][level];
        xt::xtensor_fixed<coord_t, xt::xshape<DIM>> cc;
        cc[0]          = i0;
        cc[1]          = jj;
        const auto off = samurai::find(lca, cc);
        if (off < 0)
        {
            return nullptr;
        }
        return &lca[0][static_cast<std::size_t>(off)];
    };

    unsigned long long fx_short = 0, fy_short = 0, fx_miss = 0, fy_miss = 0;
    const long long    NW = static_cast<long long>(W.size());

    // ---------------------------------------------------------------- pass A
#ifdef _OPENMP
#pragma omp parallel reduction(+ : fx_short, fy_short, fx_miss, fy_miss)
#endif
    {
        std::vector<Recon2> xline, yline;
        std::vector<Face>   xface, yface;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long w = 0; w < NW; ++w)
        {
            const WorkItem  it = W[w];
            const double    h  = mesh.cell_length(it.level);
            const long long n  = it.iend - it.istart;
            const long long x0 = it.istart;

            // ---- the seven q rows j-3..j+3 over [istart-3, iend+3) ---------
            const interval_t* rq[2 * RAD + 1];
            int               map[2 * RAD + 1];
            int               nvalid = 0;
            for (int k = 0; k < 2 * RAD + 1; ++k)
            {
                rq[k] = find_row(it.level, static_cast<coord_t>(x0 - RAD), static_cast<coord_t>(it.j - RAD + k));
                if (rq[k] == nullptr)
                {
                    (k == RAD) ? fx_miss++ : fy_miss++;
                    map[k] = -1;
                }
                else
                {
                    if (rq[k]->start > static_cast<coord_t>(x0 - RAD) || rq[k]->end < static_cast<coord_t>(it.iend + RAD))
                    {
                        (k == RAD) ? fx_short++ : fy_short++;
                    }
                    map[k] = k;
                    nvalid++;
                }
            }
            if (map[RAD] < 0 || nvalid == 0)
            {
                continue;
            }
            for (int k = 0; k < 2 * RAD + 1; ++k)
            {
                if (map[k] >= 0)
                {
                    continue;
                }
                for (int d2 = 1; d2 < 2 * RAD + 1; ++d2)
                {
                    if (k - d2 >= 0 && map[k - d2] >= 0)
                    {
                        map[k] = map[k - d2];
                        break;
                    }
                    if (k + d2 < 2 * RAD + 1 && map[k + d2] >= 0)
                    {
                        map[k] = map[k + d2];
                        break;
                    }
                }
            }
            auto qat = [&](int k, long long x) -> const double*
            {
                const interval_t* rr = rq[map[k]];
                const long long   lo = static_cast<long long>(rr->start);
                const long long   hi = static_cast<long long>(rr->end) - 1;
                const long long   xc = std::min(std::max(x, lo), hi);
                return qd + static_cast<std::size_t>(static_cast<long long>(rr->index) + xc) * NC;
            };
            const long long cbase = static_cast<long long>(rq[RAD]->index);
            if (c.order == 2)
            {
                Rows5 q5;
                q5.q = qd;
                for (int k = 0; k < 5; ++k)
                {
                    const interval_t* rr = rq[map[RAD - 2 + k]];
                    q5.index[k]          = static_cast<long long>(rr->index);
                    q5.lo[k]             = static_cast<long long>(rr->start);
                    q5.hi[k]             = static_cast<long long>(rr->end) - 1;
                }
                gks2_row(c, q5, x0, it.iend, h, dt, stage, cbase, FR, xline, yline);
                continue;
            }

            // ================= x faces =====================================
            const std::size_t nxf = static_cast<std::size_t>(n + 3); // face columns x0-1 .. iend+1
            xline.assign(5 * nxf, Recon2());
            for (int r = 0; r < 5; ++r)
            {
                const int krow = r + 1; // rows j-2 .. j+2
                Recon2*   XL   = &xline[static_cast<std::size_t>(r) * nxf];
                for (long long cx = x0 - 1; cx <= it.iend; ++cx)
                {
                    const std::size_t m = static_cast<std::size_t>(cx - (x0 - 1));

                    weno_normal_pair(c, XL[m].right, XL[m + 1].left, qat(krow, cx - 2), qat(krow, cx - 1), qat(krow, cx), qat(krow, cx + 1), qat(krow, cx + 2), h);
                }
                if (!c.center_from_flux)
                {
                    for (long long f = x0; f <= it.iend; ++f)
                    {
                        const std::size_t m = static_cast<std::size_t>(f - (x0 - 1));

                        center_5th_normal_face(c, XL[m], qat(krow, f - 2), qat(krow, f - 1), qat(krow, f), qat(krow, f + 1), h);
                    }
                }
            }

            xface.assign(static_cast<std::size_t>(n + 1), Face());
            for (long long f = x0; f <= it.iend; ++f)
            {
                const std::size_t m = static_cast<std::size_t>(f - (x0 - 1));
                Face&             F = xface[static_cast<std::size_t>(f - x0)];
                for (int g = 0; g < ng; ++g)
                {
                    F.gx[g] = c.gauss_loc[g] * h / 2.0;
                }
                F.line = xline[2 * nxf + m];

                weno5_tangential(c, F, xline[0 * nxf + m], xline[1 * nxf + m], xline[2 * nxf + m], xline[3 * nxf + m], xline[4 * nxf + m], h);
                if (!c.center_from_flux)
                {
                    center_5th_multi(c, F, xline[0 * nxf + m], xline[1 * nxf + m], xline[2 * nxf + m], xline[3 * nxf + m], xline[4 * nxf + m], h);
                    bool reduce = false;
                    for (int g = 0; g < ng; ++g)
                    {
                        if (F.gauss[g].center.reduce)
                        {
                            reduce = true;
                        }
                    }
                    if (reduce)
                    {
                        for (int g = 0; g < ng; ++g)
                        {
                            center_3rd_multi(c, F.gauss[g].center, F.gx[g], xline[1 * nxf + m].center, xline[2 * nxf + m].center, xline[3 * nxf + m].center, h);
                        }
                    }
                }
                for (int g = 0; g < ng; ++g)
                {
                    gks2d::FaceState2d s;
                    face_to_state(F.gauss[g], s);
                    const gks2d::FaceFlux2d ff = c.smooth_flux ? gks2d::face_flux_2d_smooth(s, dt, c.gas)
                                                               : gks2d::face_flux_2d(s, dt, c.gas, c.center_from_flux);

                    if (f < it.iend)
                    {
                        double* pf  = FR.at(static_cast<std::size_t>(cbase + f), SLOT_XLO, stage, g, 0);
                        double* pft = FR.at(static_cast<std::size_t>(cbase + f), SLOT_XLO, stage, g, 1);
                        for (std::size_t v = 0; v < NC; ++v)
                        {
                            pf[v]  = ff.f[v];
                            pft[v] = ff.f_t[v];
                        }
                    }
                    if (f > x0)
                    {
                        double* pf  = FR.at(static_cast<std::size_t>(cbase + f - 1), SLOT_XHI, stage, g, 0);
                        double* pft = FR.at(static_cast<std::size_t>(cbase + f - 1), SLOT_XHI, stage, g, 1);
                        for (std::size_t v = 0; v < NC; ++v)
                        {
                            pf[v]  = ff.f[v];
                            pft[v] = ff.f_t[v];
                        }
                    }
                }
            }

            // ================= y faces =====================================
            // face rows stored: j-1 (scratch), j, j+1, j+2 (scratch)
            const std::size_t nyc = static_cast<std::size_t>(n + 4); // columns x0-2 .. iend+1
            yline.assign(4 * nyc, Recon2());
            for (long long x = x0 - 2; x <= it.iend + 1; ++x)
            {
                const std::size_t m = static_cast<std::size_t>(x - (x0 - 2));
                for (int cy = -1; cy <= 1; ++cy)
                {
                    const int krow = RAD + cy;
                    double    t[5][4];
                    for (int s = 0; s < 5; ++s)
                    {
                        ychange_to_x(t[s], qat(krow - 2 + s, x));
                    }
                    const std::size_t rr = static_cast<std::size_t>(cy + 1);

                    weno_normal_pair(c, yline[rr * nyc + m].right, yline[(rr + 1) * nyc + m].left, t[0], t[1], t[2], t[3], t[4], h);
                }
                if (!c.center_from_flux)
                {
                    for (int fr = 0; fr < 2; ++fr)
                    {
                        const std::size_t rr   = static_cast<std::size_t>(fr + 1);
                        const int         krow = RAD + fr;
                        double            t1[4], t2[4], t3[4], t4[4];
                        ychange_to_x(t1, qat(krow - 2, x));
                        ychange_to_x(t2, qat(krow - 1, x));
                        ychange_to_x(t3, qat(krow, x));
                        ychange_to_x(t4, qat(krow + 1, x));

                        center_5th_normal_face(c, yline[rr * nyc + m], t1, t2, t3, t4, h);
                    }
                }
            }

            yface.assign(static_cast<std::size_t>(2 * n), Face());
            for (int fr = 0; fr < 2; ++fr)
            {
                const std::size_t rr = static_cast<std::size_t>(fr + 1);
                Recon2*           YL = &yline[rr * nyc];
                for (long long x = x0; x < it.iend; ++x)
                {
                    const std::size_t m = static_cast<std::size_t>(x - (x0 - 2));
                    Face&             F = yface[static_cast<std::size_t>(fr) * static_cast<std::size_t>(n) + static_cast<std::size_t>(x - x0)];
                    for (int g = 0; g < ng; ++g)
                    {
                        F.gx[g] = c.gauss_loc[g] * h / 2.0;
                    }
                    F.line = YL[m];
                    // the face-local tangent axis of a y face is -x (YchangetoX):
                    // the stencil is fed in DECREASING x, verbatim as the reference

                    weno5_tangential(c, F, YL[m + 2], YL[m + 1], YL[m], YL[m - 1], YL[m - 2], h);
                    if (!c.center_from_flux)
                    {
                        center_5th_multi(c, F, YL[m + 2], YL[m + 1], YL[m], YL[m - 1], YL[m - 2], h);
                        bool reduce = false;
                        for (int g = 0; g < ng; ++g)
                        {
                            if (F.gauss[g].center.reduce)
                            {
                                reduce = true;
                            }
                        }
                        if (reduce)
                        {
                            for (int g = 0; g < ng; ++g)
                            {
                                center_3rd_multi(c, F.gauss[g].center, F.gx[g], YL[m + 1].center, YL[m].center, YL[m - 1].center, h);
                            }
                        }
                    }
                    for (int g = 0; g < ng; ++g)
                    {
                        gks2d::FaceState2d s;
                        face_to_state(F.gauss[g], s);
                        const gks2d::FaceFlux2d ff = c.smooth_flux ? gks2d::face_flux_2d_smooth(s, dt, c.gas)
                                                                   : gks2d::face_flux_2d(s, dt, c.gas, c.center_from_flux);

                        const int               slot = (fr == 0) ? SLOT_YLO : SLOT_YHI;
                        double*                 pf   = FR.at(static_cast<std::size_t>(cbase + x), slot, stage, g, 0);
                        double*                 pft  = FR.at(static_cast<std::size_t>(cbase + x), slot, stage, g, 1);
                        for (std::size_t v = 0; v < NC; ++v)
                        {
                            pf[v]  = ff.f[v];
                            pft[v] = ff.f_t[v];
                        }
                    }
                }
            }
        }
    }

    D.foot_x_short += fx_short;
    D.foot_y_short += fy_short;
    D.foot_x_missing += fx_miss;
    D.foot_y_missing += fy_miss;

    // ------------------------------------------------- pass A / pass B seam
    // MPI only, and only when some coarse/fine face straddles a subdomain
    // boundary anywhere in the run (a global decision: the exchange is
    // collective over the neighbourhood, so a rank with no cross face of its
    // own must still take part). Uniform and single-rank runs never enter.
    if (flux_exchange != nullptr)
    {
        (*flux_exchange)(stage);
    }

    // ---------------------------------------------------------------- pass B
    if (!RF.empty())
    {
        apply_reflux(RF, FR, stage, c, D);
    }

    // ---------------------------------------------------------------- pass C
    // Accumulation order of the uniform reference update: per Gauss point,
    // bottom y face, top y face, left x face, right x face.
    // Flux limiter (ppf non-null): after Xg is formed, every face whose limiter
    // fires gets Xg[slot][g] = w_g * X** (namespace ppflux); an untriggered face
    // is not touched.
    std::size_t ppf_k = 0; // leaf ordinal = index into ppf->topo / 4 (serial for_each_cell)
    const double ppf_tau = dt * (c.timecoefficient[stage][0][0] + ((stage > 0) ? c.timecoefficient[stage][1][0] : 0.0));
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cell)
                           {
                               const std::size_t fl   = static_cast<std::size_t>(cell.index);
                               const double      h    = mesh.cell_length(cell.level);
                               const double      area = h * h;

                               double Xg[4][NGAUSS_MAX][NC];
                               for (int slot = 0; slot < 4; ++slot)
                               {
                                   double nrm[2];
                                   nrm[0] = (slot < 2) ? 1.0 : 0.0;
                                   nrm[1] = (slot < 2) ? 0.0 : 1.0;
                                   for (int g = 0; g < ng; ++g)
                                   {
                                       for (std::size_t v = 0; v < NC; ++v)
                                       {
                                           double Flux = 0.0;
                                           for (int s = 0; s < stage + 1; ++s)
                                           {
                                               const double* pf  = FR.at(fl, slot, s, g, 0);
                                               const double* pft = FR.at(fl, slot, s, g, 1);
                                               Flux              = Flux
                                                    + c.gauss_weight[g]
                                                          * (c.timecoefficient[stage][s][0] * pf[v] + c.timecoefficient[stage][s][1] * pft[v]);
                                           }
                                           Xg[slot][g][v] = Flux;
                                       }
                                       hgks2d::local_to_global_inplace(Xg[slot][g], nrm);
                                   }
                               }

                               if (ppf != nullptr)
                               {
                                   ppf_apply(*ppf, ppf_k, fl, h, stage, ppf_tau, c, FR, Xg);
                                   ++ppf_k;
                               }

                               for (std::size_t v = 0; v < NC; ++v)
                               {
                                   qw[fl * NC + v]   = q_old[fl * NC + v];
                                   double total_flux = 0.0;
                                   for (int g = 0; g < ng; ++g)
                                   {
                                       total_flux += h * Xg[SLOT_YLO][g][v];
                                       total_flux += -h * Xg[SLOT_YHI][g][v];
                                       total_flux += h * Xg[SLOT_XLO][g][v];
                                       total_flux += -h * Xg[SLOT_XHI][g][v];
                                   }
                                   qw[fl * NC + v] += total_flux / area;
                               }

                               // ---- what left through the physical boundary
                               if (bacc != nullptr)
                               {
                                   const long long ci = static_cast<long long>(cell.indices[0]);
                                   const long long cj = static_cast<long long>(cell.indices[1]);
                                   const long long Nx = std::llround(c.Lx / h);
                                   const long long Ny = std::llround(c.Ly / h);
                                   for (std::size_t v = 0; v < NC; ++v)
                                   {
                                       for (int g = 0; g < ng; ++g)
                                       {
                                           if (cj == 0)
                                           {
                                               bacc[v] += h * Xg[SLOT_YLO][g][v];
                                           }
                                           if (cj + 1 == Ny)
                                           {
                                               bacc[v] += -h * Xg[SLOT_YHI][g][v];
                                           }
                                           if (ci == 0)
                                           {
                                               bacc[v] += h * Xg[SLOT_XLO][g][v];
                                           }
                                           if (ci + 1 == Nx)
                                           {
                                               bacc[v] += -h * Xg[SLOT_XHI][g][v];
                                           }
                                       }
                                   }
                               }
                           });
}
} // namespace
