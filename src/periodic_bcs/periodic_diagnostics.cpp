#include "periodic_bcs/periodic_diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace exaconstit::periodic {

namespace {

/// a / b for the dimensionless ratios: 0 when both are 0, infinity when only b is
double Ratio(const double a, const double b) {
    if (b > 0.0) {
        return a / b;
    }
    return a > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
}

/// Largest |entry| of a 3x3 matrix
double MaxAbs(const mfem::DenseMatrix& A) {
    double m = 0.0;
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            m = std::max(m, std::abs(A(i, j)));
        }
    }
    return m;
}

} // namespace

PeriodicDiagnosticRows MakePeriodicDiagnosticRows(const PeriodicSolverDiagnostics& solver,
                                                  const double sigma_voigt[6],
                                                  const double volume,
                                                  const double F_ref_avg[9]) {
    PeriodicDiagnosticRows rows;

    // Constraint consistency: max |C v - g|, relative to the size of the constraint's values
    const double scale = std::max(solver.constraint_rhs_max, solver.constraint_cv_max);
    rows.consistency[0] = solver.constraint_residual_max;
    rows.consistency[1] = solver.constraint_rhs_max;
    rows.consistency[2] = Ratio(solver.constraint_residual_max, scale);
    for (std::size_t k = 0; k < 3; k++) {
        rows.consistency[3 + k] = Ratio(solver.constraint_residual_axis_max[k], scale);
    }

    // F_bar and the average theorem on the tied entries, (15.1)
    double eta_F = 0.0;
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            rows.macro_F[static_cast<std::size_t>(3 * j + i)] = solver.F_bar(i, j);
            if (solver.tied[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]) {
                eta_F = std::max(eta_F, std::abs(F_ref_avg[3 * j + i] - solver.F_bar(i, j)));
            }
        }
    }
    rows.macro_F[9] = Ratio(eta_F, MaxAbs(solver.F_bar));

    // Hill-Mandel in the current configuration, (15.2): sigma_bar : L_eff against v . f_int / V
    mfem::DenseMatrix sigma(3);
    sigma(0, 0) = sigma_voigt[0];
    sigma(1, 1) = sigma_voigt[1];
    sigma(2, 2) = sigma_voigt[2];
    sigma(1, 2) = sigma(2, 1) = sigma_voigt[3];
    sigma(0, 2) = sigma(2, 0) = sigma_voigt[4];
    sigma(0, 1) = sigma(1, 0) = sigma_voigt[5];
    mfem::DenseMatrix F_inv(3), L_eff(3);
    mfem::CalcInverse(solver.F_bar, F_inv);
    mfem::Mult(solver.F_bar_dot, F_inv, L_eff);
    const double macro_power = sigma * L_eff; // Frobenius product
    const double internal_power = volume > 0.0 ? solver.internal_power / volume : 0.0;
    rows.hill_mandel[0] = macro_power;
    rows.hill_mandel[1] = internal_power;
    rows.hill_mandel[2] = internal_power - macro_power;
    rows.hill_mandel[3] = Ratio(std::abs(internal_power - macro_power), std::abs(macro_power));

    // Multiplier stress, (15.3): the boundary forces' first moment over the current volume
    mfem::DenseMatrix sigma_lambda(solver.force_moment);
    if (volume > 0.0) {
        sigma_lambda *= 1.0 / volume;
    }
    mfem::DenseMatrix difference(sigma_lambda);
    difference -= sigma;
    rows.multiplier_stress[0] = sigma_lambda(0, 0);
    rows.multiplier_stress[1] = sigma_lambda(1, 1);
    rows.multiplier_stress[2] = sigma_lambda(2, 2);
    rows.multiplier_stress[3] = 0.5 * (sigma_lambda(1, 2) + sigma_lambda(2, 1));
    rows.multiplier_stress[4] = 0.5 * (sigma_lambda(0, 2) + sigma_lambda(2, 0));
    rows.multiplier_stress[5] = 0.5 * (sigma_lambda(0, 1) + sigma_lambda(1, 0));
    rows.multiplier_stress[6] = Ratio(MaxAbs(difference), MaxAbs(sigma));
    return rows;
}

} // namespace exaconstit::periodic
