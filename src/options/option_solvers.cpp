#include "options/option_parser_v2.hpp"
#include "options/option_util.hpp"

#include <iostream>

#include "HYPRE_config.h"

#if defined(MFEM_USE_SUPERLU)
// HAVE_CUDA / HAVE_HIP: SuperLU_DIST was built to factor on the GPU (AMGF with the GPU rtmodel)
#include "superlu_dist_config.h"
#endif

namespace {
/**
 * @brief Whether a preconditioner can be used with an assembly type and runtime model
 *
 * @param assembly Assembly type of the tangent stiffness
 * @param rtmodel Runtime model
 * @param preconditioner Preconditioner asked for
 * @return true if the combination is supported
 *
 * @details The supported combinations are:
 * - EA or PA, any rtmodel: JACOBI and BLOCK_JACOBI. No global matrix is formed, so ExaConstit
 *   applies these itself (MechOperatorJacobiSmoother) from the diagonal or the 3x3 node blocks
 *   of the tangent stiffness.
 * - FULL with CPU or OPENMP: JACOBI, AMG, ILU, L1GS and CHEBYSHEV, all from hypre.
 * - FULL with GPU: JACOBI, AMG and CHEBYSHEV, the hypre preconditioners used here that run on
 *   GPUs (hypre's ILU and L1GS smoothers run on the CPU only), and AMGF (periodic BCs), which
 *   SolverOptions::validate() allows only with a GPU build of SuperLU_DIST.
 */
bool preconditioner_allowed(AssemblyType assembly,
                            RTModel rtmodel,
                            PreconditionerType preconditioner) {
    if (assembly != AssemblyType::FULL) {
        return preconditioner == PreconditionerType::JACOBI ||
               preconditioner == PreconditionerType::BLOCK_JACOBI;
    }
    if (rtmodel == RTModel::GPU) {
        return preconditioner == PreconditionerType::JACOBI ||
               preconditioner == PreconditionerType::AMG ||
               preconditioner == PreconditionerType::CHEBYSHEV ||
               preconditioner == PreconditionerType::AMGF;
    }
    return preconditioner != PreconditionerType::BLOCK_JACOBI;
}
} // namespace

LinearSolverOptions LinearSolverOptions::from_toml(const toml::value& toml_input) {
    LinearSolverOptions options;

    if (toml_input.contains("solver") || toml_input.contains("solver_type")) {
        // Support both naming conventions
        const auto& solver_key = toml_input.contains("solver") ? "solver" : "solver_type";
        options.solver_type = string_to_linear_solver_type(
            toml::find<std::string>(toml_input, solver_key));
    }

    if (toml_input.contains("preconditioner")) {
        options.preconditioner = string_to_preconditioner_type(
            toml::find<std::string>(toml_input, "preconditioner"));
    }

    if (toml_input.contains("periodic_augmentation")) {
        // Accept an integer as well as a float (periodic_augmentation = 10)
        const auto& value = toml::find(toml_input, "periodic_augmentation");
        options.periodic_augmentation = value.is_integer() ? static_cast<double>(value.as_integer())
                                                           : toml::get<double>(value);
    }

    if (toml_input.contains("periodic_formulation")) {
        options.periodic_formulation = string_to_periodic_formulation(
            toml::find<std::string>(toml_input, "periodic_formulation"));
    }

    if (toml_input.contains("abs_tol")) {
        options.abs_tol = toml::find<double>(toml_input, "abs_tol");
    }

    if (toml_input.contains("rel_tol")) {
        options.rel_tol = toml::find<double>(toml_input, "rel_tol");
    }

    if (toml_input.contains("max_iter") || toml_input.contains("iter")) {
        // Support both naming conventions
        const auto& iter_key = toml_input.contains("max_iter") ? "max_iter" : "iter";
        options.max_iter = toml::find<int>(toml_input, iter_key);
    }

    if (toml_input.contains("print_level")) {
        options.print_level = toml::find<int>(toml_input, "print_level");
    }

    if (toml_input.contains("adaptive_rel_tol")) {
        options.adaptive_rel_tol = toml::find<bool>(toml_input, "adaptive_rel_tol");
    }

    if (toml_input.contains("max_rel_tol")) {
        options.max_rel_tol = toml::find<double>(toml_input, "max_rel_tol");
    }

    return options;
}

/**
 * @brief Parse trust-region options from a TOML sub-table.
 *
 * Each field is optional — if not present in the TOML, the struct's default
 * value is preserved. This lets users override only the parameters they need
 * to tune.
 */
TrustRegionOptions TrustRegionOptions::from_toml(const toml::value& toml_input) {
    TrustRegionOptions options;

    if (toml_input.contains("delta_init")) {
        options.delta_init = toml::find<double>(toml_input, "delta_init");
    }

    if (toml_input.contains("delta_min")) {
        options.delta_min = toml::find<double>(toml_input, "delta_min");
    }

    if (toml_input.contains("delta_max")) {
        options.delta_max = toml::find<double>(toml_input, "delta_max");
    }

    if (toml_input.contains("xi_lg")) {
        options.xi_lg = toml::find<double>(toml_input, "xi_lg");
    }

    if (toml_input.contains("xi_ug")) {
        options.xi_ug = toml::find<double>(toml_input, "xi_ug");
    }

    if (toml_input.contains("xi_lo")) {
        options.xi_lo = toml::find<double>(toml_input, "xi_lo");
    }

    if (toml_input.contains("xi_uo")) {
        options.xi_uo = toml::find<double>(toml_input, "xi_uo");
    }

    if (toml_input.contains("xi_inc")) {
        options.xi_inc = toml::find<double>(toml_input, "xi_inc");
    }

    if (toml_input.contains("xi_dec")) {
        options.xi_dec = toml::find<double>(toml_input, "xi_dec");
    }

    if (toml_input.contains("xi_forced_inc")) {
        options.xi_forced_inc = toml::find<double>(toml_input, "xi_forced_inc");
    }

    if (toml_input.contains("reject_increase")) {
        options.reject_increase = toml::find<bool>(toml_input, "reject_increase");
    }

    return options;
}

NonlinearSolverOptions NonlinearSolverOptions::from_toml(const toml::value& toml_input) {
    NonlinearSolverOptions options;

    if (toml_input.contains("iter")) {
        options.iter = toml::find<int>(toml_input, "iter");
    }

    if (toml_input.contains("rel_tol")) {
        options.rel_tol = toml::find<double>(toml_input, "rel_tol");
    }

    if (toml_input.contains("abs_tol")) {
        options.abs_tol = toml::find<double>(toml_input, "abs_tol");
    }

    if (toml_input.contains("nl_solver")) {
        options.nl_solver = string_to_nonlinear_solver_type(
            toml::find<std::string>(toml_input, "nl_solver"));
    }

    if (toml_input.contains("print_info")) {
        options.print_info = toml::find<int>(toml_input, "print_info");
    }

    if (toml_input.contains("periodic_warm_start")) {
        options.periodic_warm_start = toml::find<bool>(toml_input, "periodic_warm_start");
    }

    // Parse the optional trust-region sub-table when using the dogleg solver.
    // We always parse the table if present (regardless of nl_solver) so that
    // options validation can flag inconsistent configurations later.
    if (toml_input.contains("trust_region")) {
        options.trust_region = TrustRegionOptions::from_toml(
            toml::find(toml_input, "trust_region"));
    }

    return options;
}

SolverOptions SolverOptions::from_toml(const toml::value& toml_input) {
    SolverOptions options;

    if (toml_input.contains("assembly")) {
        options.assembly = string_to_assembly_type(toml::find<std::string>(toml_input, "assembly"));
    }

    if (toml_input.contains("ea_node_blocks")) {
        options.ea_node_blocks = toml::find<bool>(toml_input, "ea_node_blocks");
    }

    if (toml_input.contains("rtmodel")) {
        options.rtmodel = string_to_rt_model(toml::find<std::string>(toml_input, "rtmodel"));
    }

    if (toml_input.contains("integ_model")) {
        options.integ_model = string_to_integration_model(
            toml::find<std::string>(toml_input, "integ_model"));
    }

    // Parse linear solver section
    if (toml_input.contains("Krylov")) {
        options.linear_solver = LinearSolverOptions::from_toml(toml::find(toml_input, "Krylov"));
    }

    // Parse nonlinear solver section (NR = Newton-Raphson)
    if (toml_input.contains("NR")) {
        options.nonlinear_solver = NonlinearSolverOptions::from_toml(toml::find(toml_input, "NR"));
    }

    return options;
}

bool LinearSolverOptions::validate() const {
    if (max_iter < 1) {
        WARNING_0_OPT("Error: LinearSolver table did not provide a positive iteration count");
        return false;
    }

    if (abs_tol < 0) {
        WARNING_0_OPT("Error: LinearSolver table provided a negative absolute tolerance");
        return false;
    }

    if (rel_tol < 0) {
        WARNING_0_OPT("Error: LinearSolver table provided a negative relative tolerance");
        return false;
    }

    if (adaptive_rel_tol && (max_rel_tol < rel_tol || max_rel_tol >= 1.0)) {
        WARNING_0_OPT("Error: LinearSolver table max_rel_tol must be at least rel_tol and "
                      "less than 1 when adaptive_rel_tol is true");
        return false;
    }

    if (solver_type == LinearSolverType::NOTYPE) {
        WARNING_0_OPT("Error: LinearSolver table did not provide a valid solver type (CG, GMRES, "
                      "MINRES, or BICGSTAB)");
        return false;
    }

    if (preconditioner == PreconditionerType::NOTYPE) {
        WARNING_0_OPT("Error: LinearSolver table did not provide a valid preconditioner type "
                      "(JACOBI, BLOCK_JACOBI, AMG, ILU, L1GS, CHEBYSHEV, AMGF)");
        return false;
    }

    // Implement validation logic
    return true;
}

/**
 * @brief Validate trust-region option ranges and consistency.
 *
 * Step-by-step verification:
 *   1. Trust-region radius bounds: delta_min must be positive and delta_max
 *      must exceed delta_min
 *   2. Initial radius must lie within [delta_min, delta_max]
 *   3. The "good" rho band [xi_lg, xi_ug] must lie inside the "ok" band
 *      [xi_lo, xi_uo] — otherwise the radius update logic is inconsistent
 *   4. Increase factors must be > 1 and decrease factor must be in (0, 1)
 *
 * Each failure is reported with WARNING_0_OPT pointing to the offending field.
 */
bool TrustRegionOptions::validate() const {
    if (delta_min <= 0.0) {
        WARNING_0_OPT("Error: TrustRegion table provided a non-positive delta_min");
        return false;
    }

    if (delta_max <= delta_min) {
        WARNING_0_OPT("Error: TrustRegion table provided delta_max <= delta_min");
        return false;
    }

    if (delta_init < delta_min || delta_init > delta_max) {
        WARNING_0_OPT(
            "Error: TrustRegion table provided delta_init outside [delta_min, delta_max]");
        return false;
    }

    if (xi_lg <= xi_lo) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_lg > xi_lo "
                      "(good band must lie inside ok band)");
        return false;
    }

    if (xi_ug >= xi_uo) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_ug < xi_uo "
                      "(good band must lie inside ok band)");
        return false;
    }

    if (xi_lg >= xi_ug) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_lg < xi_ug");
        return false;
    }

    if (xi_lo >= xi_uo) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_lo < xi_uo");
        return false;
    }

    if (xi_inc <= 1.0) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_inc > 1.0");
        return false;
    }

    if (xi_dec <= 0.0 || xi_dec >= 1.0) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_dec in (0, 1)");
        return false;
    }

    if (xi_forced_inc <= 1.0) {
        WARNING_0_OPT("Error: TrustRegion table requires xi_forced_inc > 1.0");
        return false;
    }

    return true;
}

bool NonlinearSolverOptions::validate() const {
    if (iter < 1) {
        WARNING_0_OPT("Error: NonLinearSolver table did not provide a positive iteration count");
        return false;
    }

    if (abs_tol < 0) {
        WARNING_0_OPT("Error: NonLinearSolver table provided a negative absolute tolerance");
        return false;
    }

    if (rel_tol < 0) {
        WARNING_0_OPT("Error: NonLinearSolver table provided a negative relative tolerance");
        return false;
    }

    if (print_info < 0) {
        WARNING_0_OPT("Error: NonLinearSolver table provided a negative print_info value");
        return false;
    }

    if (nl_solver != NonlinearSolverType::NR && nl_solver != NonlinearSolverType::NRLS &&
        nl_solver != NonlinearSolverType::TRDOG) {
        WARNING_0_OPT("Error: NonLinearSolver table did not provide a valid nl_solver option "
                      "(`NR`, `NRLS`, or `TRDOG`)");
        return false;
    }

    // If trust-region parameters were supplied, verify they are self-consistent.
    // We allow a TRDOG solver without a [trust_region] sub-table — the defaults
    // are applied in that case.
    if (trust_region.has_value()) {
        if (!trust_region->validate()) {
            return false;
        }
    }

    return true;
}

bool SolverOptions::validate() {
    if (!nonlinear_solver.validate())
        return false;
    if (!linear_solver.validate())
        return false;

    if (assembly == AssemblyType::NOTYPE) {
        WARNING_0_OPT(
            "Error: Solver table did not provide a valid assembly option (`FULL`, `PA`, or `EA`)");
        return false;
    }

    if (rtmodel == RTModel::NOTYPE) {
        WARNING_0_OPT("Error: Solver table did not provide a valid rtmodel option (`CPU`, "
                      "`OPENMP`, or `GPU`)");
        return false;
    }

    if (integ_model == IntegrationModel::NOTYPE) {
        WARNING_0_OPT(
            "Error: Solver table did not provide a valid integ_model option (`FULL` or `BBAR`)");
        return false;
    }

#if !defined(HYPRE_USING_GPU)
    if (rtmodel == RTModel::GPU && assembly == AssemblyType::FULL) {
        WARNING_0_OPT("Error: Solver table asked for `FULL` assembly with the `GPU` rtmodel, "
                      "which needs hypre built with GPU support: use `EA` or `PA` assembly, or "
                      "rebuild hypre and MFEM with GPU support");
        return false;
    }
#endif

    if (ea_node_blocks && assembly != AssemblyType::EA) {
        WARNING_0_OPT("Solver table: ea_node_blocks only applies to `EA` assembly: it is ignored");
    }

    // AMGF is never downgraded silently: a periodic run asked for it on purpose
    if (linear_solver.preconditioner == PreconditionerType::AMGF) {
        if (assembly != AssemblyType::FULL) {
            WARNING_0_OPT("Error: the AMGF preconditioner needs `FULL` assembly (it works on "
                          "the assembled velocity block)");
            return false;
        }
#if !defined(HAVE_CUDA) && !defined(HAVE_HIP)
        // A host-only SuperLU_DIST would factor and solve the subspace of a GPU run on the CPU:
        // refused, so that AMGF with the GPU rtmodel always means the GPU build of SuperLU_DIST
        if (rtmodel == RTModel::GPU) {
            WARNING_0_OPT("Error: the AMGF preconditioner with the `GPU` rtmodel needs "
                          "SuperLU_DIST built with GPU support (TPL_ENABLE_CUDALIB or "
                          "TPL_ENABLE_HIPLIB), since its subspace solve factors with "
                          "SuperLU_DIST: use the `AMG` preconditioner or the `CPU` rtmodel");
            return false;
        }
#endif
    }

    if (!preconditioner_allowed(assembly, rtmodel, linear_solver.preconditioner)) {
        if (assembly != AssemblyType::FULL) {
            WARNING_0_OPT("Solver table did not provide a valid preconditioner option when "
                          "using either `EA` or `PA` assembly: `JACOBI` and `BLOCK_JACOBI` are "
                          "the only preconditioners that can be used with those assembly options");
            WARNING_0_OPT("This can be a result of using legacy decks which did not have this "
                          "field and if so just ignore this warning.");
        } else if (rtmodel == RTModel::GPU) {
            WARNING_0_OPT("Solver table did not provide a valid preconditioner option when "
                          "using `FULL` assembly with the `GPU` rtmodel: `JACOBI`, `AMG` and "
                          "`CHEBYSHEV` are the only preconditioners that run on the GPU");
        } else {
            WARNING_0_OPT("Solver table did not provide a valid preconditioner option: "
                          "`BLOCK_JACOBI` is only available with `EA` or `PA` assembly");
        }
        WARNING_0_OPT("Updating the preconditioner value for you to `JACOBI`");
        linear_solver.preconditioner = PreconditionerType::JACOBI;
    }

    if (nonlinear_solver.nl_solver == NonlinearSolverType::TRDOG &&
        linear_solver.adaptive_rel_tol) {
        WARNING_0_OPT("Solver table: adaptive_rel_tol is not used by the `TRDOG` nonlinear "
                      "solver: its linear solves use rel_tol");
    }

    // Implement validation logic
    return true;
}
