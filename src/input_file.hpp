// Copyright (C) 2026 Qirong Tu, Mengjia Wu, Gaoxiang Xiang; SPDX-License-Identifier: GPL-3.0-or-later

// The input file: one inputs/NAME.in per run, lines "key = value" (# starts a
// comment). Unknown, duplicate or inapplicable keys are errors; the fixed
// physics of every case is set here. Outputs go to ../out/NAME.{bin,uv,json}.

#pragma once

#include "case_setup.hpp"

namespace
{
namespace input_file
{
inline std::string trim(const std::string& s)
{
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}
inline double number(const std::string& key, const std::string& value)
{
    std::size_t end = 0;
    double x = 0;
    try { x = std::stod(value, &end); }
    catch (...) { throw std::runtime_error(key + ": expected a finite number, got '" + value + "'"); }
    if (end != value.size() || !std::isfinite(x))
        throw std::runtime_error(key + ": expected a finite number, got '" + value + "'");
    return x;
}
inline long long integer(const std::string& key, const std::string& value)
{
    std::size_t end = 0;
    long long x = 0;
    try { x = std::stoll(value, &end); }
    catch (...) { throw std::runtime_error(key + ": expected an integer, got '" + value + "'"); }
    if (end != value.size()) throw std::runtime_error(key + ": expected an integer, got '" + value + "'");
    return x;
}
inline bool yesno(const std::string& key, const std::string& value)
{
    if (value == "yes") return true;
    if (value == "no") return false;
    throw std::runtime_error(key + ": expected yes or no, got '" + value + "'");
}
} // namespace input_file

inline void read_input(const std::filesystem::path& input, RunOpts& O)
{
    using namespace input_file;
    const std::set<std::string> keys{
        "case", "finest_cells", "levels", "criterion", "tolerance", "lohner_threshold",
        "lohner_variables", "buffer_cells", "adapt_every", "cfl", "gauss_points",
        "positivity_flux_limiter",
        "vortex_scheme", "coarse_fine_correction", "two_level_static", "output_times",
        "max_steps", "load_balance_every", "regime", "order", "slope_limiter"};
    std::ifstream stream(input);
    if (!stream) throw std::runtime_error("cannot open input file " + input.string());
    if (input.extension() != ".in") throw std::runtime_error("input file must end in .in");
    std::map<std::string, std::string> values;
    std::string line;
    unsigned lineno = 0;
    while (std::getline(stream, line))
    {
        ++lineno;
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const auto eq = line.find('=');
        const std::string where = input.string() + ":" + std::to_string(lineno) + ": ";
        if (eq == std::string::npos || line.find('=', eq + 1) != std::string::npos)
            throw std::runtime_error(where + "expected key = value");
        const auto key = trim(line.substr(0, eq)), value = trim(line.substr(eq + 1));
        if (!keys.count(key)) throw std::runtime_error(where + "unknown key '" + key + "'");
        if (value.empty()) throw std::runtime_error(where + "empty value for " + key);
        if (!values.emplace(key, value).second) throw std::runtime_error(where + "duplicate key '" + key + "'");
    }
    for (const auto& key : {"case", "finest_cells"})
        if (!values.count(key)) throw std::runtime_error(std::string("missing required key '") + key + "'");
    const std::string which = values.at("case");
    const bool shock = which == "shock_tube_re200" || which == "shock_tube_re1000";
    if (which == "accuracy") { O.case_name = which; O.kind = CaseKind::Accuracy; }
    else if (which == "vortex" || which == "vortex_liu") { O.case_name = which; O.kind = CaseKind::Vortex; }
    else if (which == "dmr") { O.case_name = which; O.kind = CaseKind::Dmr; }
    else if (which == "riemann") { O.case_name = "riemann2d_c3"; O.kind = CaseKind::Riemann; }
    else if (which == "shear") { O.case_name = "shear2d"; O.kind = CaseKind::Shear; }
    else if (which == "shear_wave") { O.case_name = "shear_wave"; O.kind = CaseKind::ShearWave; }
    else if (shock) { O.case_name = "vshock"; O.kind = CaseKind::VShock; }
    else throw std::runtime_error("case: expected accuracy, vortex, vortex_liu, riemann, dmr, shear, shear_wave, shock_tube_re200 or shock_tube_re1000");
    // Fixed case physics.
    if (shock)
    {
        O.reynolds = which == "shock_tube_re200" ? 200.0 : 1000.0;
        O.prandtl = 0.73;
        O.cfl_override = 0.365;
    }
    if (which == "shear") { O.prandtl = 0.73; O.g0_center = "5th"; }
    if (which == "shear_wave") { O.prandtl = 0.73; O.g0_center = "5th"; }
    if (which == "vortex") { O.vx_box = 20.0; O.adapt_every = 10; }
    if (which == "vortex_liu") { O.vx_box = 10.0; O.t_stop = 2.0; } // Liu, Xing & Li 2026: [0,10]^2, t = 2, CFL 0.5
    if (which == "shock_tube_re1000") O.adapt_every = 10;
    O.lo.eps = 0.01;
    O.lo.vars = which == "shear" ? "u" : which == "dmr" ? "rp" : "r";
    O.lo.combine = which == "dmr" ? 1 : 0;
    std::string criterion = "uniform";
    if (values.count("criterion")) criterion = values.at("criterion");
    if (criterion != "uniform" && criterion != "mr" && criterion != "lohner")
        throw std::runtime_error("criterion: expected uniform, mr or lohner");
    O.adapt = criterion != "uniform";
    O.lo.on = criterion == "lohner";
    if (O.lo.on && !(shock || which == "shear" || which == "dmr" || which == "vortex_liu"))
        throw std::runtime_error("criterion = lohner has no paper recipe for this case");
    auto require = [&](bool ok, const std::string& key) {
        if (!ok) throw std::runtime_error(key + ": not a variable parameter for this case/criterion");
    };
    auto nonnegative = [&](const std::string& key, const std::string& value, long long max) {
        auto x = integer(key, value);
        if (x < 0 || x > max) throw std::runtime_error(key + ": integer outside supported range 0.." + std::to_string(max));
        return x;
    };
    auto positive = [&](const std::string& key, const std::string& value) {
        double x = number(key, value);
        if (!(x > 0)) throw std::runtime_error(key + ": must be positive");
        return x;
    };
    std::string times = which == "vortex" ? "2.5,5,7.5" : "";
    samurai::args::load_balancing_at = 0;
    for (const auto& [key, value] : values)
    {
        if (key == "case" || key == "criterion") continue;
        if (key == "finest_cells")
        {
            O.ncells = nonnegative(key, value, std::numeric_limits<int>::max());
            if (O.ncells == 0) throw std::runtime_error("finest_cells: must be positive");
        }
        else if (key == "levels") O.nlev = static_cast<int>(nonnegative(key, value, 20));
        else if (key == "max_steps") O.max_steps = nonnegative(key, value, std::numeric_limits<long long>::max());
        else if (key == "tolerance") O.eps = positive(key, value);
        else if (key == "lohner_threshold") { require(O.lo.on, key); O.lo.rref = positive(key, value); }
        else if (key == "lohner_variables")
        {
            require(O.lo.on && which != "dmr" && which != "shock_tube_re1000" && which != "vortex_liu", key);
            if (value != (which == "shear" ? "u" : "r") && value != "ruvp")
                throw std::runtime_error(key + ": expected " + (which == "shear" ? "u" : "r") + " or ruvp");
            O.lo.vars = value;
        }
        else if (key == "buffer_cells") { require(O.lo.on, key); O.amr_buffer = static_cast<int>(nonnegative(key, value, 2)); }
        else if (key == "adapt_every")
        {
            require(which != "vortex" && which != "dmr" && which != "shock_tube_re1000", key);
            O.adapt_every = static_cast<int>(nonnegative(key, value, std::numeric_limits<int>::max()));
            if (!O.adapt_every) throw std::runtime_error(key + ": must be positive");
        }
        else if (key == "load_balance_every")
        {
            require(shock || which == "shear" || which == "dmr", key);
            samurai::args::load_balancing_at = static_cast<uint32_t>(nonnegative(key, value, std::numeric_limits<uint32_t>::max()));
        }
        else if (key == "cfl")
        {
            require(which == "accuracy" || which == "riemann" || which == "dmr", key);
            O.cfl_override = positive(key, value);
            if (O.cfl_override > 1.0) throw std::runtime_error("cfl: must be <= 1");
        }
        else if (key == "gauss_points")
        {
            require(which == "accuracy" || which == "riemann", key);
            O.gauss_override = static_cast<int>(nonnegative(key, value, 3));
            if (!O.gauss_override) throw std::runtime_error(key + ": expected 1, 2 or 3");
        }
        else if (key == "positivity_flux_limiter") { require(which == "riemann" || which == "dmr", key); O.pp_flux = yesno(key, value); }
        else if (key == "vortex_scheme")
        {
            require(which == "vortex", key);
            if (value != "smooth" && value != "prod" && value != "prod-cc")
                throw std::runtime_error(key + ": expected smooth, prod or prod-cc");
            O.vx_scheme = value;
        }
        else if (key == "coarse_fine_correction")
        {
            require(which == "accuracy" || which == "shock_tube_re200", key);
            O.reflux_mode = static_cast<int>(nonnegative(key, value, 4));
        }
        else if (key == "order")
        {
            require(which == "vortex_liu", key);
            if (value != "5" && value != "2") throw std::runtime_error("order: expected 5 (HGKS) or 2 (second-order GKS)");
            O.order = value == "2" ? 2 : 5;
        }
        else if (key == "slope_limiter")
        {
            require(which == "vortex_liu", key);
            if (value != "vanleer" && value != "none") throw std::runtime_error("slope_limiter: expected vanleer or none");
            O.central_slope = value == "none";
        }
        else if (key == "regime")
        {
            require(which == "shear_wave", key);
            if (value != "layer" && value != "tube") throw std::runtime_error("regime: expected layer or tube");
            O.sw_regime = value;
        }
        else if (key == "two_level_static") { require(which == "accuracy" || which == "shear_wave", key); O.two_level = yesno(key, value); }
        else if (key == "output_times") { require(which == "shock_tube_re200", key); times = value; }
    }
    if (which == "shear_wave" && O.sw_regime.empty()) throw std::runtime_error("shear_wave needs regime = layer or tube");
    if (values.count("slope_limiter") && O.order != 2) throw std::runtime_error("slope_limiter: needs order = 2");
    if (O.two_level && (O.adapt || O.nlev != 1))
        throw std::runtime_error("two_level_static = yes requires criterion = uniform and levels = 1");
    if (!O.two_level && (O.adapt ? O.nlev == 0 : O.nlev != 0))
        throw std::runtime_error("criterion = uniform requires levels = 0 (except two_level_static); adaptive criteria require levels > 0");
    if (O.lo.on)
    {
        if (!values.count("lohner_threshold")) throw std::runtime_error("lohner_threshold is required for criterion = lohner");
        O.lo.rcrs = O.lo.rref * 0.25;
        O.lo.wts.assign(O.lo.vars.size(), O.lo.vars == "ruvp" ? 0.25 : 1.0);
    }
    if (!times.empty())
    {
        std::size_t start = 0;
        for (;;)
        {
            const auto end = times.find(',', start);
            const auto token = trim(times.substr(start, end == std::string::npos ? end : end - start));
            const double t = positive("output_times", token);
            const double stop = which == "vortex" ? 10.0 : 1.0;
            if (t > stop || (!O.dump_times.empty() && t <= O.dump_times.back()))
                throw std::runtime_error("output_times: times must increase strictly and not exceed the case final time");
            O.dump_times.push_back(t);
            O.dump_times_s.push_back(token);
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }
    // samurai's command-line overrides: epsilon = the tolerance; regularity
    // infinity = no override of mra_config().regularity(1); rel_detail false
    // (the solver's configuration sets relative_detail(true) itself).
    samurai::args::epsilon = O.eps;
    samurai::args::regularity = std::numeric_limits<double>::infinity();
    samurai::args::rel_detail = false;
    const auto absolute = std::filesystem::absolute(input);
    if (absolute.parent_path().filename() != "inputs") throw std::runtime_error("place the input file in a case's inputs/ directory");
    O.tag = input.stem().string();
    if (O.tag.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") != std::string::npos)
        throw std::runtime_error("input basename may contain only letters, digits, underscore, dash and dot");
    const auto out = absolute.parent_path().parent_path() / "out";
    if (par::rank() == 0) std::filesystem::create_directories(out);
    O.dump = (out / (O.tag + ".bin")).string();
    if (par::rank() == 0)
    {
        std::cout << std::setprecision(17) << "# Resolved parameters: " << input.string() << '\n'
                  << "case = " << which << "\nfinest_cells = " << O.ncells << "\nlevels = " << O.nlev
                  << "\ncriterion = " << criterion << "\ntolerance = " << O.eps
                  << "\nlohner_threshold = " << O.lo.rref << "\nlohner_coarsen = " << O.lo.rcrs
                  << "\nlohner_variables = " << O.lo.vars << "\nlohner_combine = " << (O.lo.combine ? "max" : "sum")
                  << "\nbuffer_cells = " << O.amr_buffer << "\nadapt_every = " << O.adapt_every
                  << "\nload_balance_every = " << samurai::args::load_balancing_at
                  << "\nmax_steps = " << O.max_steps << "\ncfl_override = " << O.cfl_override
                  << "\ngauss_points_override = " << O.gauss_override
                  << "\npositivity_flux_limiter = " << (O.pp_flux ? "yes" : "no")
                  << "\nvortex_scheme = " << O.vx_scheme << "\norder = " << O.order
                  << "\nslope_limiter = " << (O.order != 2 ? "-" : O.central_slope ? "none" : "vanleer")
                  << "\ncoarse_fine_correction = " << O.reflux_mode
                  << "\ntwo_level_static = " << (O.two_level ? "yes" : "no") << "\noutput_times = " << times
                  << "\nreynolds = " << O.reynolds << "\nprandtl = " << O.prandtl
                  << "\ng0_center = " << O.g0_center << "\nvortex_box = " << O.vx_box << "\nfinal_time_override = " << O.t_stop
                  << "\nregularity = 1\nlohner_epsilon = 0.01\npositivity_prediction = yes"
                  << "\nconservation_at_snapshots = yes\nprediction_radius = " << PRED_RADIUS << "\ngraduation_width = 1"
                  << "\nsamurai_regularity_override = none\nsamurai_relative_detail_override = no\nrelative_detail = yes"
                  << "\noutput = " << O.dump << '\n';
        std::cout << "lohner_weights =";
        for (double w : O.lo.wts) std::cout << ' ' << w;
        std::cout << '\n';
    }
}
} // namespace
