#pragma once

#include "mfem.hpp"

#include <functional>

#include "periodic_bcs/periodic_constraints.hpp"

/**
 * @file periodic_warm_start.hpp
 * @brief The periodic warm start at a boundary-condition change (theory manual §13.4, (13.2c))
 *
 * When the essential values jump (new corner velocities at a BC change, deltaF), the previous
 * step's state is projected through the tangent to a consistent first iterate:
 * \f[
 *     \begin{bmatrix} K_e & C_e^T \\ C_e & 0 \end{bmatrix}
 *     \begin{bmatrix} \delta v \\ \delta \lambda \end{bmatrix}
 *     = \begin{bmatrix} R + K_{full}\,\delta_F + C_e^T \lambda^{(n)} \\
 *                       C (v^{(n)} + \delta_F) - g^{(n+1)} \end{bmatrix},
 *     \qquad
 *     v = v^{(n)} - \delta v, \quad \lambda = \lambda^{(n)} - \delta\lambda ,
 * \f]
 * which is (13.2c) with ExaConstit's sign convention (the increments are solved for with the
 * residual itself on the right-hand side, then subtracted). For a linear material the result is
 * the exact solution of the step. The essential entries of \f$\delta v\f$ are zero (identity rows
 * of \f$K_e\f$, no essential columns in \f$C_e\f$), so the essential DOFs keep \f$v^{(n)}\f$
 * there; the caller sets them to their new values afterwards (SystemDriver::UpdateVelocity).
 */

namespace exaconstit::periodic {

/// Linear solve x = A^{-1} b used by the warm start (SystemDriver passes its Krylov solver)
using LinearSolve = std::function<void(mfem::Operator& A, const mfem::Vector& b, mfem::Vector& x)>;

/**
 * @brief Solve the warm start (13.2c) and update the multipliers
 *
 * @param constraints The periodic constraint (C, C_e)
 * @param K_e         Tangent with the essential rows and columns eliminated
 * @param force       \f$R + K_{full}\,\delta_F\f$ with the essential rows zeroed (what
 *                    NonlinearMechOperator::GetUpdateBCsAction() returns in its last argument)
 * @param v_target    \f$v^{(n)} + \delta_F\f$: the previous velocity with the new essential values
 * @param g           Constraint right-hand side of the new step
 * @param lambda      In: \f$\lambda^{(n)}\f$; out: \f$\lambda^{(n)} - \delta\lambda\f$
 * @param dv          Out: \f$\delta v\f$ (the new velocity is \f$v^{(n)} - \delta v\f$)
 * @param solve       The linear solve
 */
void SolvePeriodicWarmStart(PeriodicConstraints& constraints,
                            const mfem::Operator& K_e,
                            const mfem::Vector& force,
                            const mfem::Vector& v_target,
                            const mfem::Vector& g,
                            mfem::Vector& lambda,
                            mfem::Vector& dv,
                            const LinearSolve& solve);

} // namespace exaconstit::periodic
