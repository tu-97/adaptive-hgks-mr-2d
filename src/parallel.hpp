// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang
// SPDX-License-Identifier: GPL-3.0-or-later

// MPI: global reductions, an all-gather of variable-length vectors, and the
// load-balancing cadence. In a serial (OpenMP) build every reduction returns
// its argument and the balancer does nothing.
//
// Every decision that all ranks must take together (the adaptation fixed
// point, the positivity check, the face-flux exchange) goes through par::all /
// par::sum, otherwise the next collective would deadlock.

#pragma once

#include "common.hpp"

namespace
{
namespace par
{
#ifdef SAMURAI_WITH_MPI
inline boost::mpi::communicator& world()
{
    static boost::mpi::communicator w;
    return w;
}
#endif

inline int rank()
{
#ifdef SAMURAI_WITH_MPI
    return world().rank();
#else
    return 0;
#endif
}

inline int size()
{
#ifdef SAMURAI_WITH_MPI
    return world().size();
#else
    return 1;
#endif
}

inline double sum(double v)
{
#ifdef SAMURAI_WITH_MPI
    return boost::mpi::all_reduce(world(), v, std::plus<double>());
#else
    return v;
#endif
}

inline double max(double v)
{
#ifdef SAMURAI_WITH_MPI
    return boost::mpi::all_reduce(world(), v, boost::mpi::maximum<double>());
#else
    return v;
#endif
}

inline double min(double v)
{
#ifdef SAMURAI_WITH_MPI
    return boost::mpi::all_reduce(world(), v, boost::mpi::minimum<double>());
#else
    return v;
#endif
}

inline unsigned long long sum(unsigned long long v)
{
#ifdef SAMURAI_WITH_MPI
    return boost::mpi::all_reduce(world(), v, std::plus<unsigned long long>());
#else
    return v;
#endif
}

inline long long sum(long long v)
{
#ifdef SAMURAI_WITH_MPI
    return boost::mpi::all_reduce(world(), v, std::plus<long long>());
#else
    return v;
#endif
}

inline std::size_t sum_sz(std::size_t v)
{
    return static_cast<std::size_t>(sum(static_cast<unsigned long long>(v)));
}

// logical AND over the ranks
inline bool all(bool v)
{
#ifdef SAMURAI_WITH_MPI
    return boost::mpi::all_reduce(world(), v, std::logical_and<bool>());
#else
    return v;
#endif
}

// bitwise OR over the ranks, in place (the census bit maps of boundary.hpp)
inline void bor(std::vector<unsigned long long>& v)
{
#ifdef SAMURAI_WITH_MPI
    MPI_Allreduce(MPI_IN_PLACE, v.data(), static_cast<int>(v.size()), MPI_UNSIGNED_LONG_LONG, MPI_BOR, static_cast<MPI_Comm>(world()));
#else
    (void) v;
#endif
}

// All-gather of a variable-length vector of double or long long, in rank
// order; cnt/dsp receive the per-rank counts and offsets. Serial: a copy.
template <class T>
inline void allgather_v(const std::vector<T>& mine, std::vector<T>& all, std::vector<int>& cnt, std::vector<int>& dsp)
{
#ifdef SAMURAI_WITH_MPI
    MPI_Comm     comm = static_cast<MPI_Comm>(world());
    const int    np   = size();
    const int    n    = static_cast<int>(mine.size());
    MPI_Datatype ty   = std::is_same_v<T, double> ? MPI_DOUBLE : MPI_LONG_LONG;
    cnt.assign(static_cast<std::size_t>(np), 0);
    dsp.assign(static_cast<std::size_t>(np), 0);
    MPI_Allgather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
    int tot = 0;
    for (int r = 0; r < np; ++r)
    {
        dsp[static_cast<std::size_t>(r)] = tot;
        tot += cnt[static_cast<std::size_t>(r)];
    }
    all.assign(static_cast<std::size_t>(tot), T{});
    MPI_Allgatherv(mine.empty() ? nullptr : mine.data(), n, ty, all.empty() ? nullptr : all.data(), cnt.data(), dsp.data(), ty, comm);
#else
    cnt.assign(1, static_cast<int>(mine.size()));
    dsp.assign(1, 0);
    all = mine;
#endif
}
} // namespace par

// Load balancing of the solver's own adaptation paths (the boundary-aware
// Harten sweep and the Löhner adaptation), with the strategy, weight and
// cadence of samurai's Adapt (mr/adapt.hpp): the Hilbert space-filling curve,
// uniform weights, a rebalance on adaptation 0, L, 2L, ... with L =
// load_balance_every (input key; 0 = never). The periodic Harten path uses
// samurai's Adapt, which balances itself with the same rule.
class Rebalancer
{
  public:

    // call once after every adaptation
    template <class Field>
    void after_adaptation(Field& q)
    {
#ifdef SAMURAI_WITH_MPI
        if (samurai::args::load_balancing_at > 0 && (m_count % static_cast<unsigned long long>(samurai::args::load_balancing_at)) == 0)
        {
            m_balancer.load_balance(samurai::load_balancing::weight::uniform(), q);
        }
#else
        (void) q;
#endif
        ++m_count;
    }

  private:

    unsigned long long m_count = 0;
#ifdef SAMURAI_WITH_MPI
    samurai::load_balancing::LoadBalancer<samurai::load_balancing::SFC<samurai::load_balancing::Hilbert>> m_balancer;
#endif
};
} // namespace
