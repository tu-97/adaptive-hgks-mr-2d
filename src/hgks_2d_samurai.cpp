// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software: you may redistribute it and/or modify it
// under the GNU General Public License, version 3 or any later version.
// This program is distributed WITHOUT ANY WARRANTY; without even the implied
// warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See LICENSE.
// Gas-kinetic kernel ported from gks2d-str (X. Ji, GPL-3.0, commit 0636dd0d).
// Mesh and MR operators from samurai 0.33.0 (BSD-3-Clause).
// Original kernel copyright (c) 2022 jixingxing1234 (X. Ji).

// Two-dimensional high-order gas-kinetic scheme (HGKS) on a samurai
// multiresolution mesh: WENO5 reconstruction, gas-kinetic interface flux at
// each face Gauss point, two-stage fourth-order (S2O4) time stepping, Harten
// multiresolution or Löhner adaptation, conservative coarse/fine correction.
// For comparison on the same meshes, the vortex case vortex_liu also runs the
// second-order GKS of gks2d-str (input key order = 2: van Leer reconstruction,
// one Gauss point, one-stage second-order S1O2 step, same flux).
//
// Algorithms: K. Xu, JCP 171 (2001) 289-335; X. Ji, F. Zhao, W. Shyy,
// K. Xu, JCP 356 (2018) 150-173; X. Ji, K. Xu, CiCP 28(2) (2020) 539-590.
//
// Usage: hgks_2d_samurai inputs/NAME.in   (OpenMP build, or mpirun for MPI)
//
// Modules (included in dependency order; one translation unit):
//   common.hpp           library headers, constants
//   parallel.hpp         MPI reductions, all-gather, load-balancing cadence
//   case_setup.hpp       run options, scheme presets, test cases, mesh levels
//   input_file.hpp       the input file
//   initial_state.hpp    initial data, two-level mesh, exact solutions
//   boundary.hpp         boundary conditions, corner and boundary-band ghosts
//   reflux.hpp           flux register, coarse/fine correction (Prop. 1), MPI flux exchange
//   positivity.hpp       positivity limiters of the prediction and of the flux
//   prediction.hpp       interlevel prediction, Eq. (11) and Eq. (14), ghost update
//   transfer_guard.hpp   field transfer of the solver's own adaptation
//   flux_stage.hpp       reconstruction (WENO5; van Leer for order 2), fluxes, one stage, time step
//   mr_adapt.hpp         Harten multiresolution adaptation
//   lohner.hpp           Löhner indicator and adaptation
//   output.hpp           leaf dump, run record (JSON), diagnostics, summary
//   time_loop.hpp        one run: setup, initial adaptation, time loop

#include "common.hpp"
#include "parallel.hpp"
#include "case_setup.hpp"
#include "input_file.hpp"
#include "initial_state.hpp"
#include "boundary.hpp"
#include "reflux.hpp"
#include "positivity.hpp"
#include "prediction.hpp"
#include "transfer_guard.hpp"
#include "flux_stage.hpp"
#include "mr_adapt.hpp"
#include "lohner.hpp"
#include "output.hpp"
#include "time_loop.hpp"

int main(int argc, char* argv[])
{
    if (argc != 2 || argv[1][0] == '-')
    {
        std::fprintf(stderr, "Usage: %s inputs/NAME.in\n", argv[0]);
        return 2;
    }
    samurai::initialize(); // starts MPI; no command-line options are parsed
    try
    {
        // Only rank 0 writes stdout (every printed quantity is global); stderr
        // stays open on every rank.
        if (par::rank() != 0)
        {
            if (std::freopen("/dev/null", "w", stdout) == nullptr)
            {
                std::fprintf(stderr, "rank %d: could not silence stdout\n", par::rank());
            }
        }

        RunOpts O;
        read_input(argv[1], O);
        const std::string metrics = O.dump.substr(0, O.dump.size() - 4) + ".json";

        int nthreads = 1;
#ifdef _OPENMP
        nthreads = omp_get_max_threads();
#endif
        std::printf("# HGKS 2D on samurai -- case %s, pred_radius %d, %d thread(s)\n", O.case_name.c_str(), PRED_RADIUS, nthreads);
        if (par::size() > 1)
        {
            std::printf("# MPI: %d ranks\n", par::size());
        }
        std::printf("# nlev=%d adapt=%d two_level=%d eps=%g reg=%g adapt_every=%d\n", O.nlev, O.adapt, O.two_level, O.eps, MR_REGULARITY,
                    O.adapt_every);

        const RunOut r = run_one(O);
        if (par::rank() == 0)
        {
            print_summary(O, r);
            write_json(metrics, O, r);
            std::printf("wrote %s\n", metrics.c_str());
        }
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "Input/run error: %s\n", e.what());
#ifdef SAMURAI_WITH_MPI
        MPI_Abort(MPI_COMM_WORLD, 2);
#else
        samurai::finalize();
#endif
        return 2;
    }
    samurai::finalize();
    return 0;
}
