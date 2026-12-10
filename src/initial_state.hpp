// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Initial data of every case (cell averages, so that the data are valid on
// every level of an adapted mesh), the static two-level mesh of the accuracy
// and shear-wave tests, and the exact solutions used by the error norms.

#pragma once

#include "case_setup.hpp"

namespace
{
// [ref: accuracy_test.cpp:455 ICfor_sinwave_2d] exact cell average of
// rho = 1 - 0.2 sin(pi (x + y)), u = v = p = 1.
inline double sinwave_cell_average(long long i, long long j, double dx, double dy)
{
    const double pi     = 3.14159265358979323846;
    const double xleft  = static_cast<double>(i) * dx;
    const double xright = static_cast<double>(i + 1) * dx;
    const double yleft  = static_cast<double>(j) * dy;
    const double yright = static_cast<double>(j + 1) * dy;
    const double k1     = std::sin(pi * (xright + yright));
    const double k2     = std::sin(pi * (xright + yleft));
    const double k3     = std::sin(pi * (xleft + yright));
    const double k4     = std::sin(pi * (xleft + yleft));
    return 1.0 - 0.2 / pi / pi / dx / dy * ((k1 - k2) - (k3 - k4));
}

// Lax-Liu configuration 3 as printed in Mi et al. 2026 CPC 110413, Eq. (23):
// the quadrants meet at (0.8, 0.8); lower-left / lower-right / upper-right /
// upper-left, primitive (rho, u, v, p).
const double C3_CORNER = 0.8;
const double C3_Z1[4]  = {0.138, 1.206, 1.206, 0.029};
const double C3_Z2[4]  = {0.5323, 0.0, 1.206, 0.3};
const double C3_Z3[4]  = {1.5, 0.0, 0.0, 1.5};
const double C3_Z4[4]  = {0.5323, 1.206, 0.0, 0.3};

// Double shear layer (Minion & Brown, JCP 138 (1997), Eq. (18), thin layer):
// u = tanh(r (y - 0.25)) for y <= 0.5, tanh(r (0.75 - y)) above,
// v = delta sin(2 pi (x + 0.25)), r = 80, delta = 0.05. Both the source and
// Bell, Colella & Glaz (1989) solve the incompressible equations; here
// rho = 1 and p = 100 (reference Mach number 0.0845) for the compressible ones.
const double SHEAR_RHO   = 80.0;  // layer width parameter r
const double SHEAR_DELTA = 0.05;  // transverse perturbation amplitude
const double SHEAR_P     = 100.0; // reference pressure (compressible reduction)

inline void shear_primitive(double x, double y, double P[4])
{
    const double pi = 3.14159265358979323846;
    P[0] = 1.0;
    P[1] = (y <= 0.5) ? std::tanh(SHEAR_RHO * (y - 0.25))
                      : std::tanh(SHEAR_RHO * (0.75 - y));
    P[2] = SHEAR_DELTA * std::sin(2.0 * pi * (x + 0.25));
    P[3] = SHEAR_P;
}

// Viscous shock tube (Daru & Tenaud 2009, sec. 3): diaphragm at x = 1/2,
// rho = 120, p = 120/gamma on the left, rho = 1.2, p = 1.2/gamma on the right,
// at rest. Point values at the cell centre: the states are uniform on each side.
const double VS_XDIA = 0.5;
inline void vshock_primitive(double x, double gamma, double P[4])
{
    const double rho = (x < VS_XDIA) ? 120.0 : 1.2;
    P[0] = rho;
    P[1] = 0.0;
    P[2] = 0.0;
    P[3] = rho / gamma;
}

// Isentropic vortex (Shu, ICASE 97-65 sec. 4.4; Yee, Sandham & Djomehri, JCP
// 150 (1999) sec. 4.1), as in the WENO driver euler_2d_vortex_p5.cpp: periodic
// box of size L, free stream rho = p = 1, (U, V) = (1, 1), centre (L/2, L/2),
// strength b = 5, gamma = 1.4:
// dU = -(b/2pi) e^{(1-r^2)/2} (y-y0), dV = (b/2pi) e^{(1-r^2)/2} (x-x0),
// T = 1 - (gamma-1) b^2/(8 gamma pi^2) e^{1-r^2}, rho = T^{1/(gamma-1)}, p = rho^gamma.
// The exact solution at time t is the data translated by (t, t); the nearest
// periodic image of the centre is used. Cell averages by the tensor 5x5
// Gauss-Legendre rule.
const double VX_B = 5.0, VX_UINF = 1.0, VX_VINF = 1.0;
const double VX_PI = 3.14159265358979323846;
inline void vortex_state(double x, double y, double t, double gam, double q[4])
{
    const double twopi = 2.0 * VX_PI;
    double       dx    = x - (vortex::x0 + VX_UINF * t);
    double       dy    = y - (vortex::y0 + VX_VINF * t);
    dx -= vortex::L * std::floor(dx / vortex::L + 0.5); // nearest periodic image
    dy -= vortex::L * std::floor(dy / vortex::L + 0.5);
    const double r2  = dx * dx + dy * dy;
    const double ex  = std::exp(0.5 * (1.0 - r2));
    const double du  = -(VX_B / twopi) * dy * ex;
    const double dv  = (VX_B / twopi) * dx * ex;
    const double T   = 1.0 - (gam - 1.0) * VX_B * VX_B / (8.0 * gam * VX_PI * VX_PI) * ex * ex;
    const double rho = std::pow(T, 1.0 / (gam - 1.0));
    const double p   = std::pow(rho, gam);
    const double u   = VX_UINF + du;
    const double v   = VX_VINF + dv;
    q[0]             = rho;
    q[1]             = rho * u;
    q[2]             = rho * v;
    q[3]             = p / (gam - 1.0) + 0.5 * rho * (u * u + v * v);
}
constexpr int    VX_GLN         = 5;
constexpr double VX_GLX[VX_GLN] = {-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640};
constexpr double VX_GLW[VX_GLN] = {0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891};
inline void vortex_cell_average(double xc, double yc, double h, double t, double gam, double out[4])
{
    for (int c = 0; c < 4; ++c)
    {
        out[c] = 0.0;
    }
    const double hh = 0.5 * h;
    double       val[4];
    for (int i = 0; i < VX_GLN; ++i)
    {
        for (int j = 0; j < VX_GLN; ++j)
        {
            vortex_state(xc + hh * VX_GLX[i], yc + hh * VX_GLX[j], t, gam, val);
            const double w = 0.25 * VX_GLW[i] * VX_GLW[j];
            for (int c = 0; c < 4; ++c)
            {
                out[c] += w * val[c];
            }
        }
    }
}

// Shear wave: conserved cell averages by the same 5x5 Gauss-Legendre rule.
inline void shear_wave_cell_average(double xc, double yc, double h, double gam, double out[4])
{
    for (int c = 0; c < 4; ++c)
    {
        out[c] = 0.0;
    }
    const double hh = 0.5 * h;
    for (int i = 0; i < VX_GLN; ++i)
    {
        for (int j = 0; j < VX_GLN; ++j)
        {
            const double x = xc + hh * VX_GLX[i];
            const double y = yc + hh * VX_GLX[j];
            const double u = (shear_wave::u0 / std::sqrt(2.0)) * std::sin(2.0 * VX_PI * (x + y));
            const double P[4] = {shear_wave::rho0, u, -u, shear_wave::p0};
            double W[4];
            hgks2d::primvar_to_convar_2d(W, P, gam);
            const double w = 0.25 * VX_GLW[i] * VX_GLW[j];
            for (int c = 0; c < 4; ++c)
            {
                out[c] += w * W[c];
            }
        }
    }
}

// Initial data on the current leaves of q.
template <class Field>
void set_initial_condition(Field& q, const RunOpts& O, const Config& c)
{
    const auto&  mesh  = q.mesh();
    const double gamma = c.gas.gamma;
    samurai::for_each_cell(mesh[samurai::MRMeshId::cells],
                           [&](auto& cell)
                           {
                               const long long i   = static_cast<long long>(cell.indices[0]);
                               const long long j   = static_cast<long long>(cell.indices[1]);
                               const double    dxc = mesh.cell_length(cell.level);
                               double*         d   = q.data() + static_cast<std::size_t>(cell.index) * NC;
                               double          P[4] = {0.0, 0.0, 0.0, 0.0};
                               switch (O.kind)
                               {
                                   case CaseKind::Riemann:
                                   {
                                       const double  xc = cell.center(0);
                                       const double  yc = cell.center(1);
                                       const double* z  = nullptr;
                                       if (xc < C3_CORNER && yc < C3_CORNER)
                                       {
                                           z = C3_Z1;
                                       }
                                       else if (xc >= C3_CORNER && yc < C3_CORNER)
                                       {
                                           z = C3_Z2;
                                       }
                                       else if (xc >= C3_CORNER && yc >= C3_CORNER)
                                       {
                                           z = C3_Z3;
                                       }
                                       else
                                       {
                                           z = C3_Z4;
                                       }
                                       for (int v = 0; v < 4; ++v)
                                       {
                                           P[v] = z[v];
                                       }
                                       break;
                                   }
                                   case CaseKind::VShock: vshock_primitive(cell.center(0), gamma, P); break;
                                   case CaseKind::Dmr:
                                   {
                                       // pointwise at the cell centre: the sharpest description of the jump
                                       const double* W = (cell.center(0) < dmr::shock_x(cell.center(1), 0.0)) ? dmr::post : dmr::pre;
                                       for (std::size_t v = 0; v < NC; ++v)
                                       {
                                           d[v] = W[v];
                                       }
                                       return;
                                   }
                                   case CaseKind::Vortex: vortex_cell_average(cell.center(0), cell.center(1), dxc, 0.0, gamma, d); return;
                                   case CaseKind::ShearWave: shear_wave_cell_average(cell.center(0), cell.center(1), dxc, gamma, d); return;
                                   case CaseKind::Shear:
                                   {
                                       // conservative cell average by 2x2 Gauss-Legendre (O(h^4) data)
                                       const double g  = 0.5 / std::sqrt(3.0);
                                       const double xc = cell.center(0);
                                       const double yc = cell.center(1);
                                       for (std::size_t v = 0; v < NC; ++v)
                                       {
                                           d[v] = 0.0;
                                       }
                                       for (int gy = 0; gy < 2; ++gy)
                                       {
                                           for (int gx = 0; gx < 2; ++gx)
                                           {
                                               double Pg[4], Wg[4];
                                               shear_primitive(xc + (gx == 0 ? -g : g) * dxc, yc + (gy == 0 ? -g : g) * dxc, Pg);
                                               hgks2d::primvar_to_convar_2d(Wg, Pg, gamma);
                                               for (std::size_t v = 0; v < NC; ++v)
                                               {
                                                   d[v] += 0.25 * Wg[v];
                                               }
                                           }
                                       }
                                       return;
                                   }
                                   case CaseKind::Accuracy:
                                       P[0] = sinwave_cell_average(i, j, dxc, dxc);
                                       P[1] = 1.0;
                                       P[2] = 1.0;
                                       P[3] = 1.0;
                                       break;
                               }
                               hgks2d::primvar_to_convar_2d(d, P, gamma);
                           });
}

// Static two-level mesh (two_level_static = yes): the left half x < mid one
// level coarser than the right half.
template <class Mesh>
void make_two_level_mesh(Mesh& mesh, double x_split)
{
    using mesh_id_t           = samurai::MRMeshId;
    const std::uint8_t F_KEEP = static_cast<std::uint8_t>(samurai::CellFlag::keep);
    const std::uint8_t F_CRS  = static_cast<std::uint8_t>(samurai::CellFlag::coarsen);

    auto tag = samurai::make_scalar_field<std::uint8_t>("tag", mesh);
    tag.resize();
    tag.fill(0);
    samurai::for_each_cell(mesh[mesh_id_t::cells],
                           [&](auto& cl)
                           {
                               tag[cl] = (cl.center(0) < x_split) ? F_CRS : F_KEEP;
                           });
    auto new_ca = samurai::update_cell_array_from_tag(mesh[mesh_id_t::cells], tag);
    samurai::make_graduation(new_ca,
                             mesh.domain_pyramid(),
                             mesh.mpi_neighbourhood(),
                             mesh.periodicity(),
                             mesh.graduation_width(),
                             mesh.max_stencil_radius());
    Mesh new_mesh{new_ca, mesh};
    mesh.swap(new_mesh);
}
} // namespace
