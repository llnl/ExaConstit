/**
 * @file test_example_crystal_state.cpp
 * @brief Checks the starting hardness set by examples/user_classes/my_crystal_initial_state.cpp
 *
 * The test reads an input deck written from example_crystal_state.toml.in (its path is the first
 * command line argument, the example's variant the second), builds the SimulationState and the
 * material model (MultiExaModel) exactly as the mechanics driver does, and reads the result
 * through the inputs the user classes see (UserInputCatalog: reference_coords, grains, hardness):
 * - hardened_layer: hardness / (1 + 0.5 exp(-(1 - z) / 0.1)) is the same at every quadrature
 *   point on every rank: ExaCMech's uniform starting hardness, scaled by the example's factor.
 *   The run has points near the top surface, where the factor is up to 1.5.
 * - grain_scatter: all points of a grain have the same hardness, on every rank (the 3 grains
 *   spread through the cube, so with 2 ranks a grain has points on both), the grains do not all
 *   have the same one, and the largest and smallest differ by less than a factor exp(1.2): each factor
 *   lies within exp(+-0.6) of 1, 6 standard deviations of the log-normal factor of spread 0.1.
 *
 * Part of the extensive suite (EXACONSTIT_ENABLE_EXTENSIVE_TESTS). Run with 1 or 2 ranks:
 *     mpirun -np 2 ./test_example_crystal_state <deck>.toml hardened_layer
 */

#include "models/mechanics_multi_model.hpp"
#include "options/option_parser_v2.hpp"
#include "sim_state/simulation_state.hpp"
#include "utilities/user_classes.hpp"

#include "mfem.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

/** @brief Input deck path and example variant, from the command line */
std::string g_deck_path;
std::string g_variant;

TEST(ExampleCrystalState, StartingHardness) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    ExaOptions options;
    options.parse_options(g_deck_path, rank);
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

    if (g_variant == "hardened_layer") {
        // The example's layer: top surface z = 1, depth 0.1, +50% at the surface
        double h0_min = 1e300, h0_max = -1e300, factor_max = 0.0;
        for (int p = 0; p < num_points; p++) {
            const double factor = 1.0 + 0.5 * std::exp(-(1.0 - position(p, 2)) / 0.1);
            const double h0 = hardness(p) / factor;
            h0_min = std::min(h0_min, h0);
            h0_max = std::max(h0_max, h0);
            factor_max = std::max(factor_max, factor);
        }
        MPI_Allreduce(MPI_IN_PLACE, &h0_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &h0_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &factor_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_GT(h0_min, 0.0);
        EXPECT_LE(h0_max - h0_min, 1e-12 * h0_max)
            << "hardness / factor varies: " << h0_min << " to " << h0_max;
        // The top layer of elements has points within 0.1 of the surface
        EXPECT_GT(factor_max, 1.1);
    } else if (g_variant == "grain_scatter") {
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
        // Two factors within exp(+-0.6) of 1 differ by less than exp(1.2)
        EXPECT_LT(highest / lowest, std::exp(1.2));
    } else {
        FAIL() << "unknown variant '" << g_variant << "'";
    }
}

} // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    mfem::Hypre::Init();
    ::testing::InitGoogleTest(&argc, argv);
    int result = 1;
    if (argc < 3) {
        std::cerr << "usage: test_example_crystal_state <input deck> <variant>" << std::endl;
    } else {
        g_deck_path = argv[1];
        g_variant = argv[2];
        result = RUN_ALL_TESTS();
    }
    MPI_Finalize();
    return result;
}
