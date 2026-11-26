/**
 * @file test_example_crystal_state.cpp
 * @brief Checks the starting hardness set by examples/user_classes/my_crystal_initial_state.cpp
 *
 * The test reads an input deck written from example_crystal_state.toml.in (its path is the first
 * argument after gtest's flags, the example's variant the second), builds the SimulationState
 * and the material model (MultiExaModel) exactly as the mechanics driver does, and reads the
 * result through the inputs the user classes see (UserInputCatalog: reference_coords, grains,
 * hardness).
 * h0 below is ExaCMech's own starting hardness, from the model and the material properties.
 * - hardened_layer: hardness = h0 (1 + 0.5 exp(-(1 - z) / 0.1)) at every quadrature point on
 *   every rank. The run has points near the top surface, where the factor is up to 1.5.
 * - grain_scatter: all points of a grain have the same hardness, on every rank (the 3 grains
 *   spread through the cube, so with 2 ranks a grain has points on both), the grains do not all
 *   have the same one, and the largest and smallest differ by less than a factor exp(1.2):
 *   each factor lies within exp(+-0.6) of 1, 6 standard deviations of the log-normal factor of
 *   spread 0.1.
 * - doubled: the function form instead of a class (DoubleExaCMechHardness in
 *   test_user_functions.cpp, through SimulationState): hardness = 2 h0 at every point.
 * - hardened_layer_floc: hardened_layer with a state variable file (floc) and num_vars in the
 *   deck, which an ExaCMech material ignores: the same values as hardened_layer.
 * The other decks give no state variable count or values: ExaCMech needs neither.
 *
 * Part of the extensive suite (EXACONSTIT_ENABLE_EXTENSIVE_TESTS). Run with 1 or 2 ranks, in
 * exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='ExampleCrystalState.*' <deck>.toml \
 *         hardened_layer
 */

#include "exaconstit_tests.hpp"

#include "models/mechanics_multi_model.hpp"
#include "options/option_parser_v2.hpp"
#include "sim_state/simulation_state.hpp"
#include "utilities/user_classes.hpp"

#include "mfem.hpp"

#include "ECMech_cases.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

TEST(ExampleCrystalState, StartingHardness) {
    // The input deck and the example's variant are the arguments after gtest's flags
    const auto& arguments = exaconstit::test::Arguments();
    ASSERT_GE(arguments.size(), 2u) << "usage: exaconstit_tests "
                                       "--gtest_filter='ExampleCrystalState.*' <input deck> "
                                       "<variant>";
    const std::string& deck_path = arguments[0];
    const std::string& variant = arguments[1];
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    ExaOptions options;
    options.parse_options(deck_path, rank);
    auto sim_state = std::make_shared<SimulationState>(options);
    // The constructor runs ExaCMech's setup and then the example's initialize_function
    auto model = std::make_shared<MultiExaModel>(sim_state, options);

    // The values as the example sees them, after it ran (a 1-rank run always owns the material;
    // with 2 ranks the auto mesh is split so both own elements)
    ASSERT_TRUE(sim_state->IsRegionActive(0));
    exaconstit::UserInputCatalog catalog(sim_state, 0, exaconstit::UserPhase::INITIALIZE);
    const std::vector<std::string> names = {"reference_coords", "grains", "hardness"};
    catalog.Check(names, "test_example_crystal_state");
    const exaconstit::user::Inputs inputs = catalog.Gather(names);
    const auto& position = inputs["reference_coords"];
    const auto& grains = inputs["grains"];
    const auto& hardness = inputs["hardness"];
    ASSERT_EQ(hardness.vdim, 1) << "evptn_FCC_A has one hardening variable";
    const int num_points = hardness.num_points();
    ASSERT_GT(num_points, 0);

    // ExaCMech's starting hardness for these material properties
    const auto& material = options.materials[0];
    const std::string shortcut = material.model.exacmech->shortcut;
    std::unique_ptr<ecmech::matModelBase> ecmech_model(ecmech::makeMatModel(shortcut));
    ASSERT_NE(ecmech_model, nullptr) << "unknown ExaCMech model " << shortcut;
    std::vector<int> opts;
    std::vector<double> params(material.properties.properties.begin(),
                               material.properties.properties.end());
    std::vector<std::string> strs;
    ecmech_model->initFromParams(opts, params, strs);
    ecmech_model->complete();
    std::vector<std::string> hist_names;
    std::vector<double> hist_init;
    std::vector<bool> hist_plot, hist_state;
    ecmech_model->getHistInfo(hist_names, hist_init, hist_plot, hist_state);
    auto index_map = ecmech::modelParamIndexMap(shortcut);
    const double h0 = hist_init.at(index_map["index_hardness"]);
    ASSERT_GT(h0, 0.0);

    // hardened_layer_floc: the same deck with a state variable file and num_vars, which
    // ExaCMech ignores, so the result must be the same
    if (variant == "hardened_layer" || variant == "hardened_layer_floc") {
        // The example's layer: top surface z = 1, depth 0.1, +50% at the surface
        double max_error = 0.0, factor_max = 0.0;
        for (int p = 0; p < num_points; p++) {
            const double factor = 1.0 + 0.5 * std::exp(-(1.0 - position(p, 2)) / 0.1);
            max_error = std::max(max_error, std::abs(hardness(p) - h0 * factor));
            factor_max = std::max(factor_max, factor);
        }
        MPI_Allreduce(MPI_IN_PLACE, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &factor_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_LE(max_error, 1e-12 * h0) << "hardness differs from h0 * factor (h0 = " << h0
                                         << ")";
        // The top layer of elements has points within 0.1 of the surface
        EXPECT_GT(factor_max, 1.1);
    } else if (variant == "doubled") {
        double max_error = 0.0;
        for (int p = 0; p < num_points; p++) {
            max_error = std::max(max_error, std::abs(hardness(p) - 2.0 * h0));
        }
        MPI_Allreduce(MPI_IN_PLACE, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_LE(max_error, 1e-12 * h0) << "hardness differs from 2 h0 (h0 = " << h0 << ")";
    } else if (variant == "grain_scatter") {
        // Smallest and largest hardness of each grain over all ranks, and the number of ranks
        // with points of the grain (grains 1 to 3 of grains_three.txt; index 0 unused)
        constexpr int num_grains = 3;
        std::vector<double> h_min(num_grains + 1, 1e300), h_max(num_grains + 1, -1e300);
        std::vector<int> ranks_with(num_grains + 1, 0);
        for (int p = 0; p < num_points; p++) {
            const int grain = static_cast<int>(grains(p));
            ASSERT_GE(grain, 1);
            ASSERT_LE(grain, num_grains);
            h_min[grain] = std::min(h_min[grain], hardness(p));
            h_max[grain] = std::max(h_max[grain], hardness(p));
            ranks_with[grain] = 1;
        }
        MPI_Allreduce(MPI_IN_PLACE, h_min.data(), num_grains + 1, MPI_DOUBLE, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, h_max.data(), num_grains + 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, ranks_with.data(), num_grains + 1, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);
        int num_ranks = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
        double lowest = 1e300, highest = -1e300;
        int shared_grains = 0;
        for (int grain = 1; grain <= num_grains; grain++) {
            EXPECT_EQ(h_min[grain], h_max[grain]) << "grain " << grain << " has two hardnesses";
            lowest = std::min(lowest, h_min[grain]);
            highest = std::max(highest, h_max[grain]);
            shared_grains += (ranks_with[grain] > 1) ? 1 : 0;
        }
        if (num_ranks > 1) {
            EXPECT_GT(shared_grains, 0) << "no grain has points on two ranks";
        }
        EXPECT_GT(lowest, 0.0);
        EXPECT_GT(highest, lowest) << "every grain got the same hardness";
        EXPECT_GT(lowest, h0 * std::exp(-0.6));
        EXPECT_LT(highest, h0 * std::exp(0.6));
        // Two factors within exp(+-0.6) of 1 differ by less than exp(1.2)
        EXPECT_LT(highest / lowest, std::exp(1.2));
    } else {
        FAIL() << "unknown variant '" << variant << "'";
    }
}

} // namespace

