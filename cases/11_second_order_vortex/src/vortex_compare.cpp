// Second-order GKS vs HGKS at matched accuracy on uniform grids (Fig. 20, Sect. 4.8).
// Isentropic vortex exactly as in Liu, Xing & Li, Adv. Aerodyn. 8:26 (2026), Sect. 3.1 / Table 1 (their Ref. [30], Shu 1998):
// periodic [0,10]^2, mean state (rho,u,v,p) = (1,1,1,1), strength eps = 5, centre (5,5), t = 2, density errors on uniform grids.
// Added file only (no algorithmic file of gks2d-str commit 0636dd0 is changed); its own main() replaces main.cpp.
// Usage: echo "<scheme> <N> <CFL>" | ./vortex_cmp      scheme 2 = second-order GKS, 5 = HGKS
#include "fvm_gks2d.h"
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iostream>
using namespace std;

static const double PI = 3.14159265358979323846;
static const double VEPS = 5.0, L = 10.0;

// conserved variables of the exact solution at (x, y, t)
static void vortex_exact(double x, double y, double t, double* w)
{
	double xc = 5.0 + t, yc = 5.0 + t;
	double xb = x - xc, yb = y - yc;
	xb -= L * floor(xb / L + 0.5);   // nearest periodic image
	yb -= L * floor(yb / L + 0.5);
	double r2 = xb * xb + yb * yb;
	double du = -VEPS / (2.0 * PI) * exp(0.5 * (1.0 - r2)) * yb;
	double dv = VEPS / (2.0 * PI) * exp(0.5 * (1.0 - r2)) * xb;
	double dT = -(Gamma - 1.0) * VEPS * VEPS / (8.0 * Gamma * PI * PI) * exp(1.0 - r2);
	double T = 1.0 + dT, u = 1.0 + du, v = 1.0 + dv;
	double rho = pow(T, 1.0 / (Gamma - 1.0)), p = rho * T;
	w[0] = rho; w[1] = rho * u; w[2] = rho * v; w[3] = p / (Gamma - 1.0) + 0.5 * rho * (u * u + v * v);
}

// cell average by 6x6 Gauss-Legendre quadrature
static void vortex_cell_average(double x0, double x1, double y0, double y1, double t, double* w)
{
	static const double gx[6] = { -0.9324695142031521, -0.6612093864662645, -0.2386191860831969,
		0.2386191860831969, 0.6612093864662645, 0.9324695142031521 };
	static const double gw[6] = { 0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
		0.4679139345726910, 0.3607615730481386, 0.1713244923791704 };
	for (int m = 0; m < 4; m++) w[m] = 0.0;
	for (int a = 0; a < 6; a++)
		for (int b = 0; b < 6; b++)
		{
			double q[4];
			vortex_exact(0.5 * (x0 + x1) + 0.5 * (x1 - x0) * gx[a], 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * gx[b], t, q);
			for (int m = 0; m < 4; m++) w[m] += 0.25 * gw[a] * gw[b] * q[m];
		}
}

static void run(int scheme, int N, double CFL)
{
	Block2d block;
	block.uniform = false;
	block.nodex = N; block.nodey = N;
	block.ghost = 3;
	double tstop = 2.0;
	block.CFL = CFL;
	K = 3; Gamma = 1.4;
	gks2dsolver = gks2nd_2d;
	tau_type = Euler; c1_euler = 0.0; c2_euler = 0.0;   // tau = tau_num = 0, as in Liu-Xing-Li (c_tau1 = 0 for this problem)
	Mu = 0.0; Pr = 0.73; R_gas = 1;
	Fluid2d* bcvalue = new Fluid2d[4];
	reconstruction_variable = conservative;
	if (scheme == 2)
	{   // the reference code's own second-order configuration (boundary_layer.cpp): van Leer, 1 Gauss point, S1O2
		gausspoint = 1;
		wenotype = wenoz;
		cellreconstruction_2D_normal = Vanleer_normal;
		cellreconstruction_2D_tangent = Vanleer_tangent;
		g0reconstruction_2D_normal = Center_3rd_normal;
		g0reconstruction_2D_tangent = Center_3rd_tangent;
		timecoe_list_2d = S1O2_2D;
	}
	else
	{   // HGKS smooth-flow settings of the manuscript (= accuracy_sinwave_2d of gks2d-str): WENO5 linear weights, 2 Gauss points, S2O4
		gausspoint = 2;
		wenotype = linear;
		cellreconstruction_2D_normal = WENO5_normal;
		cellreconstruction_2D_tangent = WENO5_tangent;
		g0reconstruction_2D_normal = Center_5th_normal;
		g0reconstruction_2D_tangent = Center_5th_tangent;
		timecoe_list_2d = S2O4_2D;
	}
	SetGuassPoint();
	flux_function_2d = GKS2D_smooth;
	Initial_stages(block);
	block.nx = block.nodex + 2 * block.ghost;
	block.ny = block.nodey + 2 * block.ghost;
	Fluid2d* fluids = Setfluid(block);
	Interface2d* xinterfaces = Setinterface_array(block);
	Interface2d* yinterfaces = Setinterface_array(block);
	Flux2d_gauss** xfluxes = Setflux_gauss_array(block);
	Flux2d_gauss** yfluxes = Setflux_gauss_array(block);
	block.left = 0.0; block.right = L; block.down = 0.0; block.up = L;
	block.dx = (block.right - block.left) / block.nodex;
	block.dy = (block.up - block.down) / block.nodey;
	block.overdx = 1 / block.dx; block.overdy = 1 / block.dy;
	SetUniformMesh(block, fluids, xinterfaces, yinterfaces, xfluxes, yfluxes);
	for (int i = block.ghost; i < block.nx - block.ghost; i++)
		for (int j = block.ghost; j < block.ny - block.ghost; j++)
		{
			int index = i * block.ny + j;
			double x0 = (i - block.ghost) * block.dx, y0 = (j - block.ghost) * block.dy;
			vortex_cell_average(x0, x0 + block.dx, y0, y0 + block.dy, 0.0, fluids[index].convar);
		}
	periodic_boundary_left(fluids, block, bcvalue[0]);
	periodic_boundary_right(fluids, block, bcvalue[1]);
	periodic_boundary_down(fluids, block, bcvalue[2]);
	periodic_boundary_up(fluids, block, bcvalue[3]);
	Convar_to_Primvar(fluids, block);   // ghosts filled first (the converter checks every cell)

	block.t = 0; block.step = 0;
	clock_t c0 = clock();
	while (block.t < tstop)
	{
		CopyFluid_new_to_old(fluids, block);
		block.dt = Get_CFL(block, fluids, tstop);
		if ((block.t + block.dt - tstop) > 0) block.dt = tstop - block.t + 1e-16;
		for (int i = 0; i < block.stages; i++)
		{
			periodic_boundary_left(fluids, block, bcvalue[0]);
			periodic_boundary_right(fluids, block, bcvalue[1]);
			periodic_boundary_down(fluids, block, bcvalue[2]);
			periodic_boundary_up(fluids, block, bcvalue[3]);
			Convar_to_Primvar(fluids, block);
			Reconstruction_within_cell(xinterfaces, yinterfaces, fluids, block);
			Reconstruction_forg0(xinterfaces, yinterfaces, fluids, block);
			Calculate_flux(xfluxes, yfluxes, xinterfaces, yinterfaces, block, i);
			Update(fluids, xfluxes, yfluxes, block, i);
		}
		block.step++;
		block.t = block.t + block.dt;
	}
	double cpu = (double)(clock() - c0) / CLOCKS_PER_SEC;

	double e1 = 0, e2 = 0, einf = 0;
	for (int i = block.ghost; i < block.nx - block.ghost; i++)
		for (int j = block.ghost; j < block.ny - block.ghost; j++)
		{
			int index = i * block.ny + j;
			double x0 = (i - block.ghost) * block.dx, y0 = (j - block.ghost) * block.dy, w[4];
			vortex_cell_average(x0, x0 + block.dx, y0, y0 + block.dy, block.t, w);
			double d = fabs(fluids[index].convar[0] - w[0]);
			e1 += d; e2 += d * d; einf = (d > einf) ? d : einf;
		}
	e1 /= (double)(N * N); e2 = sqrt(e2 / (double)(N * N));
	printf("VORTEX scheme=%d N=%d CFL=%.3f t=%.12f steps=%d L1=%.6e L2=%.6e Linf=%.6e cpu_s=%.3f cell_updates=%.6e\n",
		scheme, N, CFL, block.t, block.step, e1, e2, einf, cpu, (double)N * N * block.step);
	fflush(stdout);
}

int main()
{
	int scheme, N; double CFL;
	if (!(cin >> scheme >> N >> CFL)) { cerr << "usage: echo \"<2|5> <N> <CFL>\" | vortex_cmp" << endl; return 1; }
	run(scheme, N, CFL);
	return 0;
}
