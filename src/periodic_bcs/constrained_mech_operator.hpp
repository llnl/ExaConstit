#pragma once

#include "mfem.hpp"

#include <cstddef>
#include <memory>

#include "periodic_bcs/periodic_constraints.hpp"

/**
 * @file constrained_mech_operator.hpp
 * @brief The mechanics residual with the periodic constraint, as one nonlinear operator on [v;
 * lambda]
 *
 * With Lagrange multipliers \f$\lambda\f$ for the periodic constraint \f$C v = g\f$, equilibrium
 * and periodicity together are the stationarity of the Lagrangian (theory manual
 * `doc/periodic_bcs_theory.md`, (6.1), §13.1):
 * \f[
 *     R(v, \lambda) = \begin{bmatrix} F_{int}(v) + C_e^T \lambda \\ C v - g \end{bmatrix} = 0 ,
 *     \qquad
 *     \frac{\partial R}{\partial (v, \lambda)} = \begin{bmatrix} K_e & C_e^T \\ C_e & 0
 * \end{bmatrix} .
 * \f]
 * - \f$F_{int}\f$ and the tangent \f$K_e\f$ come unchanged from the mechanics operator
 *   (NonlinearMechOperator in ExaConstit; any `mfem::Operator` with GetGradient() works), with the
 *   essential true DOFs (pinned corners and any ordinary velocity BCs) eliminated: their residual
 *   rows are zero and their rows / columns of \f$K_e\f$ are the identity.
 * - \f$C_e\f$ is C without the essential columns (PeriodicConstraints::GetJacobianBlock()): those
 *   velocities are known, so they neither move the multipliers nor receive reactions.
 * - The constraint residual uses all columns, \f$C v - g\f$ (the prescribed corner velocities enter
 *   it); the reaction \f$C_e^T \lambda\f$ appears in the force residual, so at equilibrium the
 *   internal forces of the boundary nodes are balanced by the periodic tractions (§13.1).
 * - \f$\|R\|\f$ of the Newton solver is the combined norm of both blocks (§13.1).
 *
 * ExaNewtonSolver and ExaNewtonLSSolver use this operator unchanged. ExaTrustRegionSolver works on
 * the condensed residual instead (CondensedMechOperator, theory manual §14.9). The
 * Jacobian (SaddlePointJacobian) is symmetric indefinite (for a symmetric K_e), so a Krylov solver
 * applied to it directly (`periodic_formulation = "SADDLE_POINT"`) must be MINRES, GMRES or
 * BiCGSTAB, not CG (§13.2). The default condensed formulation (periodic_condensation.hpp) solves
 * the same Newton step through a symmetric positive definite system, with any Krylov solver.
 *
 * Neither operator views blocks of its vectors (no `mfem::BlockOperator`, `MakeRef` or
 * `BlockVector::GetBlock()`): the blocks are copied with device kernels
 * (block_vector_utils.hpp). Views passed to hypre matrices leave the base vector's host / device
 * validity out of step with its data (found with MFEM's debug device), and copies of the blocks
 * are cheap next to the mechanics operator.
 */

namespace exaconstit::periodic {

/**
 * @brief The periodic saddle-point Jacobian \f$[K_e, C_e^T; C_e, 0]\f$ applied to [v; lambda]
 */
class SaddlePointJacobian : public mfem::Operator {
public:
    /// @param constraints Provides \f$C_e\f$ (PeriodicConstraints::GetJacobianBlock())
    explicit SaddlePointJacobian(PeriodicConstraints& constraints);

    /// Set the velocity block \f$K_e\f$ (the tangent with the essential DOFs eliminated)
    void SetVelocityBlock(const mfem::Operator& K);

    /// The velocity block \f$K_e\f$ (SaddlePointPreconditioner builds its blocks from it)
    const mfem::Operator& GetVelocityBlock() const {
        MFEM_VERIFY(m_K != nullptr, "SaddlePointJacobian: no velocity block set");
        return *m_K;
    }

    /// The constraint block \f$C_e\f$
    mfem::HypreParMatrix& GetConstraintBlock() const {
        return m_constraints.GetJacobianBlock();
    }

    /// Re-read sizes after the constraint rows changed
    void UpdateSizes();

    /// y = [K_e v + C_e^T lambda; C_e v]
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

    /// Bytes of the work vectors on this rank (memory diagnostics)
    std::size_t MemoryBytes() const;

private:
    PeriodicConstraints& m_constraints;
    /// The velocity block K_e (not owned)
    const mfem::Operator* m_K = nullptr;
    /// Number of velocity true DOFs (the offset of the multiplier block)
    int m_num_v = 0;
    /// Work copies of the blocks of x and y (velocity, multipliers), sized at the first Mult():
    /// only the saddle-point Krylov solve applies this operator, the condensed solver uses its
    /// velocity block
    mutable mfem::Vector m_v, m_lambda, m_r_v, m_r_lambda;
};

/**
 * @brief The periodic residual R(v, lambda) on [v; lambda], with SaddlePointJacobian as its
 *        gradient (see the file documentation)
 */
class ConstrainedMechOperator : public mfem::Operator {
public:
    /**
     * @param mech        The mechanics operator: Mult() = internal force residual with the
     * essential rows zeroed, GetGradient() = tangent with the essential rows / columns eliminated.
     * Its essential true DOFs must include the pinned corners
     *                    (PeriodicConstraints::GetCornerTrueDofs()).
     * @param constraints The periodic constraint
     */
    ConstrainedMechOperator(mfem::Operator& mech, PeriodicConstraints& constraints);

    /// Bytes of this operator's and its Jacobian's vectors on this rank (memory diagnostics)
    std::size_t MemoryBytes() const;

    /// Block offsets of [v; lambda]: {0, velocity true DOFs, + constraint rows}
    const mfem::Array<int>& GetBlockOffsets() const {
        return m_offsets;
    }

    /// Set the constraint right-hand side g for the current step
    /// (PeriodicConstraints::RightHandSide)
    void SetConstraintRightHandSide(const mfem::Vector& g);

    /// r = C v - g (all columns; no mechanics evaluation)
    void ConstraintResidual(const mfem::Vector& v, mfem::Vector& r) const;

    /// Re-read sizes after the constraint rows changed (PeriodicConstraints::SetMask)
    void UpdateSizes();

    /// \f$R(v, \lambda)\f$
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

    /// The block Jacobian (a SaddlePointJacobian) at x (the mechanics tangent is evaluated at the
    /// last Mult(), as for NonlinearMechOperator)
    mfem::Operator& GetGradient(const mfem::Vector& x) const override;

private:
    /// The mechanics operator (NonlinearMechOperator)
    mfem::Operator& m_mech;
    PeriodicConstraints& m_constraints;
    /// Block offsets of [v; lambda] (GetBlockOffsets())
    mfem::Array<int> m_offsets;
    /// Constraint right-hand side g (multiplier-sized)
    mfem::Vector m_g;
    /// Work copies of the blocks of x and y (velocity, multipliers)
    mutable mfem::Vector m_v, m_lambda, m_r_v, m_r_lambda;
    /// The Jacobian; its velocity block is reset at every GetGradient()
    mutable std::unique_ptr<SaddlePointJacobian> m_jacobian;
};

} // namespace exaconstit::periodic
