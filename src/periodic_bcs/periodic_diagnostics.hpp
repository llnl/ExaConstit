#pragma once

#include "mfem.hpp"

#include <array>

/**
 * @file periodic_diagnostics.hpp
 * @brief The periodic diagnostics: how well a converged periodic step satisfies its constraint
 *        and the homogenization identities (theory manual §15, "Implementation")
 *
 * Opt-in (`[PostProcessing.volume_averages] periodic_diagnostics = true`). At an output step the
 * post-processing asks the solver for PeriodicSolverDiagnostics (SystemDriver::
 * ComputePeriodicDiagnostics(): the constraint, the multipliers and the internal forces live
 * there), adds the volume averages it computes itself (the Cauchy stress over the current volume,
 * the deformation gradient over the reference volume), and MakePeriodicDiagnosticRows() turns
 * both into the rows of the four files. Every quantity is of the end of the step, on the
 * end-of-step mesh, with the stresses of the converged solution:
 *
 * - \f$\bar F\f$: the macroscopic deformation gradient from the corner positions (exact: the
 *   corners move with the affine velocity), and \f$\dot{\bar F} = \bar L \bar F_n\f$, the step's
 *   rate that the constraint right-hand side \f$g = C(\dot{\bar F} X)\f$ was built from.
 * - \f$\bar L_\mathrm{eff} = \dot{\bar F}\bar F^{-1}\f$: the macroscopic velocity gradient on the
 *   end-of-step geometry. The constraint fixes the velocity jumps by the start-of-step geometry
 *   (\f$\bar L\f$ times the start-of-step period), so \f$\tilde v = v - \bar L_\mathrm{eff} x\f$,
 *   not \f$v - \bar L x\f$, is the field that the constraint makes periodic (\f$C\tilde v = Cv -
 * g\f$ since \f$C x = C(\bar F X)\f$), and \f$\bar\sigma : \bar L_\mathrm{eff}\f$ is the
 * macroscopic power that the internal power balances exactly.
 * - \f$\langle\cdot\rangle_\Omega\f$: an average over the current volume with the solver's
 *   quadrature (ExaConstit's volume averages); \f$\langle\cdot\rangle_{\Omega_0}\f$: over the
 *   reference volume (weights \f$w_q \det J_q / \det F_q\f$).
 */

namespace exaconstit::periodic {

/**
 * @brief The solver's part of the periodic diagnostics of a converged step
 *        (SystemDriver::ComputePeriodicDiagnostics(); the same on every rank)
 */
struct PeriodicSolverDiagnostics {
    /// \f$\bar F\f$ at the end of the step, from the corner positions
    mfem::DenseMatrix F_bar{3};
    /// The step's \f$\dot{\bar F} = \bar L\bar F_n\f$ (the constraint right-hand side's rate)
    mfem::DenseMatrix F_bar_dot{3};
    /// tied[j][i]: face pair j (normal to axis j) ties velocity component i
    std::array<std::array<bool, 3>, 3> tied{};
    /// \f$\max_r |(Cv - g)_r|\f$ over the constraint rows
    double constraint_residual_max = 0.0;
    /// \f$\max_r |g_r|\f$
    double constraint_rhs_max = 0.0;
    /// \f$\max_r |(Cv)_r|\f$
    double constraint_cv_max = 0.0;
    /// \f$\max |(Cv - g)_r|\f$ over the rows whose jump spans axis k (\f$(CX_k)_r\f$ above
    /// round-off, PeriodicConstraints::GetCoordinateRows())
    std::array<double, 3> constraint_residual_axis_max{};
    /// Internal power \f$v\cdot f_\mathrm{int} = \sum_q w_q\,\sigma_q : \nabla v_q\f$ (B-bar:
    /// \f$\bar B v\f$ for \f$\nabla v\f$), end-of-step mesh, converged stresses
    double internal_power = 0.0;
    /**
     * @brief First moment of the boundary forces, \f$M_{ij} = \sum_a b_{a,i}\,x_{a,j}\f$
     *
     * \f$b = C_e^T\lambda\f$ (the multipliers' forces; \f$C_e\f$ is C without the pinned corner
     * columns) on the free DOFs and \f$b = f_\mathrm{int}\f$ (the reactions) on the essential
     * DOFs (pinned corners, velocity_bcs); x the current nodal coordinates.
     */
    mfem::DenseMatrix force_moment{3};
};

/// Rows of the four periodic diagnostics files (after Time and Volume)
struct PeriodicDiagnosticRows {
    /// Max_Cv_minus_g, Max_g, eta_C, eta_C_x, eta_C_y, eta_C_z
    std::array<double, 6> consistency{};
    /// F11, F21, F31, F12, F22, F32, F13, F23, F33 (\f$\bar F\f$ column by column), eta_F
    std::array<double, 10> macro_F{};
    /// Macro_Power, Internal_Power, HM_Residual, eta_HM
    std::array<double, 4> hill_mandel{};
    /// Sxx, Syy, Szz, Syz, Sxz, Sxy (the multiplier stress), eta_S
    std::array<double, 7> multiplier_stress{};
};

/**
 * @brief Combine the solver's diagnostics with the volume averages into the file rows
 *
 * @param solver      The solver's part
 * @param sigma_voigt \f$\bar\sigma = \langle\sigma\rangle_\Omega\f$ (xx, yy, zz, yz, xz, xy)
 * @param volume      \f$|\Omega|\f$, the current volume
 * @param F_ref_avg   \f$\langle F\rangle_{\Omega_0}\f$, column by column
 *
 * Definitions (all dimensionless ratios are 0 when numerator and denominator are both 0):
 * - eta_C = Max_Cv_minus_g / max(Max_g, max |Cv|); eta_C_k the same over the rows spanning
 *   axis k, with the same denominator.
 * - eta_F = \f$\max_{(i,j)\,\mathrm{tied}} |\langle F\rangle_{\Omega_0} - \bar F|_{ij} /
 *   \max_{ij}|\bar F_{ij}|\f$ over the entries (i, j) whose face pair j ties component i (the
 *   average theorem, (15.1), holds there only).
 * - Macro_Power = \f$\bar\sigma : \bar L_\mathrm{eff}\f$, Internal_Power = \f$v\cdot
 *   f_\mathrm{int}/|\Omega|\f$ (both per unit current volume), HM_Residual = Internal_Power -
 *   Macro_Power, eta_HM = |HM_Residual| / |Macro_Power| ((15.2) in the current configuration).
 * - Multiplier stress \f$\bar\sigma_\lambda = M/|\Omega|\f$ ((15.3) in the current
 *   configuration; written as its symmetric part), eta_S = \f$\max_{ij}|\bar\sigma_\lambda -
 *   \bar\sigma|_{ij} / \max_{ij}|\bar\sigma_{ij}|\f$.
 */
PeriodicDiagnosticRows MakePeriodicDiagnosticRows(const PeriodicSolverDiagnostics& solver,
                                                  const double sigma_voigt[6],
                                                  double volume,
                                                  const double F_ref_avg[9]);

} // namespace exaconstit::periodic
