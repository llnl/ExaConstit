// ============================================================================================
// Example 3: start an ExaCMech crystal plasticity material from a non-uniform state
//
// ExaCMech keeps the history of each integration point in one list of state variables
// (plastic strain, orientation, slip system hardening state, ...), and starts every point from
// the same values. This example changes the starting "hardness" state variable point by point.
// What "hardness" holds depends on the ExaCMech model:
//   - Voce hardening models (evptn_FCC_A, evptn_FCC_AH, evptn_BCC_A, evptn_BCC_AH): the slip
//     system strength, the critical resolved shear stress (CRSS) shared by all slip systems, a
//     stress. Scaling it by f makes the crystal f times as strong to start with.
//   - dislocation density models (evptn_FCC_B, evptn_BCC_B, evptn_HCP_A, and the Orowan models
//     evptn_FCC_C, evptn_BCC_C/D/E, evptn_BCC_MD): one or more dislocation densities. The strength grows about as the square root of a density (Taylor
//     hardening), so scaling the densities by f raises the strength by about sqrt(f).
// The example scales every hardness slot the same way, in one of two patterns:
//   variant "hardened_layer": a work-hardened layer under the top surface z = z_top (as left by
//       machining or shot peening). The hardness is raised by a factor that decays with depth:
//           h = h0 * (1 + extra * exp(-depth / layer_depth))
//       where h0 is the model's starting hardness (its initial hardness material property) and
//       depth = z_top - z.
//   variant "grain_scatter": every grain gets its own hardness, h = h0 * f, with the factor f
//       drawn from a log-normal distribution of median 1 (so f > 0 and half of the grains are
//       harder than h0). All points of a grain get the same f, on every MPI rank.
// The same pattern works for any state variable: plastic strain, orientations ("quats"),
// internal energy, or the names your own register_function gives.
//
// Where is "hardness" in the list? ExaConstit knows where each named state variable sits:
// context.state_variables lists every name of the material with its first slot (offset) and
// number of slots (length), and context.state_variable("hardness") finds one of them. For
// ExaCMech the names are eq_pl_strain_rate, eq_pl_strain, plastic_work, quats, shear_rate,
// hardness, internal_energy, relative_volume and elastic_strain (see src/options.toml); their
// slots and lengths depend on the ExaCMech model, so look them up rather than writing slot
// numbers.
//
// When does it run? Once, before the first time step, after every register_function has
// named its state variables and after ExaCMech has set its starting values. ExaCMech sets
// every named state variable except the orientations from the material properties, whatever
// the state variable file (floc / values) says; only the orientations ("quats", from the
// [Materials.Grain] table) and slots without a name keep the file's values. So the hardness
// you read here is ExaCMech's starting hardness, and editing the state variable file does not
// change it: a function like this one is the way to start from another state. What you write
// is the starting state. It does not run on a restart: the checkpoint holds the state.
//
// How to use it, step by step:
//   1. Build it (use the compiler written at the top of exaconstit_user.hpp):
//        g++ -std=c++17 -O2 -fPIC -shared -I<exaconstit>/include my_crystal_initial_state.cpp \
//            -o libmy_crystal_state.so
//      (<exaconstit> is the ExaConstit install folder; ask your system admins where it is)
//   2. In your options file, in the ExaCMech material's [Materials.State_Vars] table:
//        library_path = "./libmy_crystal_state.so"
//        initialize_function = { factory = "MakeMyCrystalState", variant = "hardened_layer" }
//      (or variant = "grain_scatter"), and, to see the hardness in ParaView or VisIt, in the
//      same [[Materials]] entry (above its tables):
//        visualize_state_vars = ["hardness"]
//   3. Run ExaConstit as usual.
// ============================================================================================
#include "exaconstit_user.hpp"

#include <cmath>
#include <random>

using namespace exaconstit::user;

// Variant "hardened_layer": hardness raised near the top surface, decaying with depth
class HardenedLayer : public InitializeFunction {
public:
    // The data needed: where each point is in the undeformed sample
    std::vector<std::string> inputs(const Context&) override { return {"reference_coords"}; }

    void initialize(const Context& context, const Inputs& inputs,
                    OutputField& state_vars) override {
        const Field& position = inputs["reference_coords"];
        // Where the hardness sits in the state variables: first slot and number of slots
        // (one per hardening variable of the ExaCMech model: 1 for the Voce models)
        const StateVariableName& hardness = context.state_variable("hardness");

        // The layer: height of the top surface, depth over which the extra hardness fades
        // (to 1/e of its surface value), and the extra hardness at the surface (0.5 = +50%).
        // Use the units of your mesh, and set z_top to the largest z of your mesh (mxyz[2]
        // for an auto mesh): points above z_top would get more than 1 + extra.
        const double z_top = 1.0;
        const double layer_depth = 0.1;
        const double extra = 0.5;

        for (int point = 0; point < context.num_points(); point++) {
            const double depth = z_top - position(point, 2); // component 2 = z
            const double factor = 1.0 + extra * std::exp(-depth / layer_depth);
            for (int k = 0; k < hardness.length; k++) {
                // state_vars(point, slot) holds the starting value set so far: scale it
                state_vars(point, hardness.offset + k) *= factor;
            }
        }
    }
};

// Variant "grain_scatter": one random hardness factor per grain
class GrainScatter : public InitializeFunction {
public:
    // The data needed: the grain of each point
    std::vector<std::string> inputs(const Context&) override { return {"grains"}; }

    void initialize(const Context& context, const Inputs& inputs,
                    OutputField& state_vars) override {
        const Field& grains = inputs["grains"];
        const StateVariableName& hardness = context.state_variable("hardness");

        // Spread of the factor: the standard deviation of ln(f). 0.1 gives about +-10%.
        const double spread = 0.1;
        // Change the seed for another sample of the same distribution
        const unsigned int seed = 12345;

        for (int point = 0; point < context.num_points(); point++) {
            // The random numbers of a grain come from its own generator, started from the
            // seed and the grain ID. Every point of the grain, on whichever MPI rank it is,
            // therefore gets the same factor, and a rerun gives the same sample (with the
            // same compiler: C++ standard libraries may draw log-normal numbers differently).
            // Starting a generator costs little next to a time step, even at every point.
            const int grain = static_cast<int>(grains(point));
            std::mt19937 generator(seed + static_cast<unsigned int>(grain));
            std::lognormal_distribution<double> distribution(0.0, spread); // median exp(0) = 1
            const double factor = distribution(generator);
            for (int k = 0; k < hardness.length; k++) {
                state_vars(point, hardness.offset + k) *= factor;
            }
        }
    }
};

// The factory named in the options file
std::unique_ptr<Function> MakeMyCrystalState(const FactoryArgs& args) {
    if (args.variant == "hardened_layer") {
        return std::make_unique<HardenedLayer>();
    }
    if (args.variant == "grain_scatter") {
        return std::make_unique<GrainScatter>();
    }
    return nullptr; // unknown variant: ExaConstit stops and tells you
}
