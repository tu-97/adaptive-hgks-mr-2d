// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// Harten multiresolution adaptation (paper Sect. 2.6).
//
// Relative details with the five-point prediction of Eq. (11), level
// tolerance eps_l = eps 2^{-d (L - l)}, refinement if |d| > 2^{s+d} eps_l,
// regularity s = 1, graduation width 1. One adaptation repeats the sweep
// until the mesh no longer changes, at most max_level - min_level times.
//
// Periodic cases use samurai's own Adapt (with the solver's prediction
// operator). Non-periodic cases need the boundary-condition ghosts of every
// level written between "ghosts updated" and "detail computed", where the
// library offers no hook, so Adapt::harten (samurai mr/adapt.hpp) is
// transcribed line by line in sweep() with that one extra fill. What must stay
// as in the library:
// * the detail set is all_cells[l] intersect (cells[l+1] union cells[l+2])
//   projected .on(l), and the loop starts at min_level - 1;
// * the criterion subset is intersection(cells[l], all_cells[l-1]).on(l-1);
// * eps_l = eps / (1 << (dim (Lmax - l))) and regularity + dim;
// * at most max_level - min_level sweeps, the fixed-point test taken before
//   the new mesh is constructed.
// There is no hysteresis band: refinement and coarsening use the same eps_l.

#pragma once

#include "boundary.hpp"
#include "transfer_guard.hpp"

namespace
{
template <class Field>
class MrAdaptation
{
    using mesh_t    = typename Field::mesh_t;
    using mesh_id_t = samurai::MRMeshId;
    using library_t = samurai::Adapt<false, decltype(pp_prediction_fn)&, Field>;

  public:

    MrAdaptation(Field& q, const Config& c, double eps)
        : m_q(q)
        , m_c(c)
        , m_cfg(samurai::mra_config().epsilon(eps).regularity(MR_REGULARITY).relative_detail(true))
        , m_detail(samurai::make_vector_field<double, NC>("mr_detail", q.mesh()))
        , m_tag(samurai::make_scalar_field<std::uint8_t>("mr_tag", q.mesh()))
    {
        if (c.periodic)
        {
            m_library.emplace(pp_prediction_fn, q);
        }
    }

    // one adaptation of the mesh of q (q carries over by the solver's prediction)
    void adapt()
    {
        if (m_library)
        {
            (*m_library)(m_cfg);
            return;
        }
        auto&             mesh = m_q.mesh();
        const std::size_t lmin = mesh.min_level();
        const std::size_t lmax = mesh.max_level();
        m_cfg.parse_args(); // what Adapt::operator() does before its sweeps
        ++calls;
        for (std::size_t i = 0; i < lmax - lmin; ++i)
        {
            m_detail.resize();
            m_detail.fill(0);
            m_tag.resize();
            m_tag.fill(0);
            ++sweeps;
            if (sweep(i))
            {
                break;
            }
        }
        m_balance.after_adaptation(m_q);
    }

    double eps_used() const
    {
        return m_cfg.epsilon();
    }
    bool boundary_aware() const
    {
        return !m_library;
    }

    // non-periodic path: adaptations, sweeps, boundary-band fill census
    unsigned long long calls = 0, sweeps = 0;
    BdryFillStats      fill;

  private:

    // one transcribed Adapt::harten sweep; true at the fixed point
    bool sweep(std::size_t ite)
    {
        auto&             mesh = m_q.mesh();
        const std::size_t lmn  = mesh.min_level();
        const std::size_t lmx  = mesh.max_level();

        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](auto& cl)
                               {
                                   m_tag[cl] = static_cast<std::uint8_t>(samurai::CellFlag::keep);
                               });
        ghost_update(m_q);
        fill_bdry_ghosts_bc(m_q, m_c.Lx, m_c.Ly, m_c.bc, fill); // the boundary band, every level

        for (std::size_t level = ((lmn > 0) ? lmn - 1 : 0); level < lmx - ite; ++level)
        {
            auto ghosts_below_cells = samurai::intersection(mesh[mesh_id_t::all_cells][level],
                                                            samurai::union_(mesh[mesh_id_t::cells][level + 1], mesh[mesh_id_t::cells][level + 2]))
                                          .on(level);
            ghosts_below_cells.apply_op(samurai::compute_detail(m_detail, m_q));
        }
        samurai::compute_relative_detail(m_detail, m_q); // relative_detail(true)

        for (std::size_t level = std::max(lmn, static_cast<std::size_t>(1)); level <= lmx - ite; ++level)
        {
            const std::size_t exponent        = DIM * (lmx - level);
            const double      eps_l           = m_cfg.epsilon() / (1 << exponent);
            const double      regularity_used = m_cfg.regularity() + DIM;
            auto subset_1 = samurai::intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);
            subset_1.apply_op(samurai::mr_criteria(m_detail, m_tag, eps_l, regularity_used));
            samurai::update_tag_subdomains(level, m_tag, true);
        }
        // (samurai::args::refine_boundary, keep_boundary_refined, is off: no CLI)

        for (std::size_t level = lmx; level > 0; --level)
        {
            auto keep_subset = samurai::intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);
            samurai::update_tag_periodic(level, m_tag);
            samurai::update_tag_subdomains(level, m_tag);
            keep_subset.apply_op(samurai::maximum(m_tag));
        }

        auto       new_ca = samurai::update_cell_array_from_tag(mesh[mesh_id_t::cells], m_tag);
        const auto tg_pre = new_ca; // pre-graduation cells (transfer-guard records)
        samurai::make_graduation(new_ca,
                                 mesh.domain_pyramid(),
                                 mesh.mpi_neighbourhood(),
                                 mesh.periodicity(),
                                 mesh.graduation_width(),
                                 mesh.max_stencil_radius());
        if (par::all(mesh[mesh_id_t::cells] == new_ca)) // every rank takes the same branch
        {
            return true;
        }
        mesh_t new_mesh{new_ca, mesh};
        fields_update(new_mesh, m_q, &tg_pre);
        mesh.swap(new_mesh);
        return false;
    }

    Field&                           m_q;
    const Config&                    m_c;
    samurai::mra_config              m_cfg;
    decltype(samurai::make_vector_field<double, NC>("", std::declval<mesh_t&>())) m_detail;
    decltype(samurai::make_scalar_field<std::uint8_t>("", std::declval<mesh_t&>())) m_tag;
    std::optional<library_t>         m_library;
    Rebalancer                       m_balance;
};
} // namespace
