#pragma once

#include "mfem.hpp"

#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/periodic_condensation.hpp"

/**
 * @file condensed_mech_operator.hpp
 * @brief The periodic mechanics problem restricted to the velocities that satisfy the constraint,
 *        for the trust-region solver (theory manual §14.9)
 *
 * The trust-region dogleg solver (ExaTrustRegionSolver) measures progress with the merit
 * \f$\tfrac12\|r\|^2\f$, the quantity it tries to reduce. On the saddle-point residual
 * \f$[r_v; r_\lambda]\f$ that sum mixes a force with a constraint violation of other units, so
 * its steps and radius would depend on the mesh length unit and the stiffness. Here the solver
 * works instead on the free part w of the velocity (§14.7): every iterate
 * \f$v = v_p + Z w\f$ satisfies the constraint exactly (\f$C_e Z = 0\f$, and \f$v_p\f$ is made
 * to satisfy it once per step), and since \f$Z^T C_e^T = 0\f$ the multipliers drop out of
 * \f[
 *     R(w) = Z^T F(v_p + Z w), \qquad \frac{\partial R}{\partial w} = Z^T K_e Z .
 * \f]
 * With the multipliers \f$\lambda^* = -Q^T F(v)\f$, which zero the non-mortar rows, the full
 * residual is \f$[Z^T F(v); 0]\f$, so \f$\tfrac12\|R\|^2\f$ is \f$\tfrac12\|r\|^2\f$ at consistent
 * multipliers: a force residual, ExaConstit's usual merit with the constraint eliminated.
 *
 * Use: SetBase() with the step's starting [v; lambda] (makes v satisfy the constraint), the
 * trust-region solve on w from 0 with CondensedStepSolver as its linear solver, then Recover().
 * w stays zero on the essential DOFs (the condensed residual and matrix are zero / identity
 * there), which keeps C v = g.
 */

namespace exaconstit::periodic {

/**
 * @brief The condensed residual R(w) = Z^T F(v_p + Z w) for the trust-region solver (see the file
 *        documentation)
 */
class CondensedMechOperator : public mfem::Operator {
public:
    /**
     * @param full      The saddle-point residual operator (provides F, the tangent and C v - g)
     * @param condensed The condensed solver (Z, Q and the condensed Krylov solve)
     */
    CondensedMechOperator(ConstrainedMechOperator& full, CondensedSaddlePointSolver& condensed);

    /// Re-read the sizes after the constraint changed
    void UpdateSizes();

    /// Base point: v_p = v - Q (C v - g) from x = [v; lambda] (satisfies the constraint exactly;
    /// collective)
    void SetBase(const mfem::Vector& x);

    /// R = Z^T F(v_p + Z w)
    void Mult(const mfem::Vector& w, mfem::Vector& R) const override;

    /// Z^T K_e Z at v_p + Z w (Mult and MultTranspose)
    mfem::Operator& GetGradient(const mfem::Vector& w) const override;

    /**
     * @brief x = [v; lambda*] with v = v_p + Z w and lambda* = -Q^T F(v)
     *
     * Reuses F(v) of the last Mult() when that was at w (the trust-region solver ends with a
     * residual evaluation at its converged iterate) and evaluates it otherwise.
     */
    void Recover(const mfem::Vector& w, mfem::Vector& x) const;

    /// Z^T K_e Z (the Jacobian of R), with the saddle-point Jacobian it comes from
    class Jacobian : public mfem::Operator {
    public:
        explicit Jacobian(const CondensedMechOperator& owner) : m_owner(owner) {}
        /// Use the velocity block of saddle_jacobian (a SaddlePointJacobian), w of size `size`
        void Set(const mfem::Operator& saddle_jacobian, int size);
        /// The SaddlePointJacobian (CondensedStepSolver sets the condensed solver up from it)
        const SaddlePointJacobian& SaddleJacobian() const {
            return *m_saddle;
        }
        /// y = Z^T K Z x
        void Mult(const mfem::Vector& x, mfem::Vector& y) const override;
        /// y = Z^T K^T Z x (the gradient of the merit, J^T R)
        void MultTranspose(const mfem::Vector& x, mfem::Vector& y) const override;

    private:
        void Apply(const mfem::Vector& x, mfem::Vector& y, bool transpose) const;
        const CondensedMechOperator& m_owner;
        const SaddlePointJacobian* m_saddle = nullptr;
        /// Work: Z x and K Z x (velocity-sized)
        mutable mfem::Vector m_zx, m_kzx;
    };

private:
    /// v = v_p + Z w
    void Velocity(const mfem::Vector& w, mfem::Vector& v) const;

    /// The saddle-point residual operator: F, the tangent and C v - g
    ConstrainedMechOperator& m_full;
    /// The condensed solver: Z, Q and the condensed Krylov solve
    CondensedSaddlePointSolver& m_condensed;
    /// The Jacobian returned by GetGradient()
    mutable Jacobian m_jacobian;
    /// v_p, the base point that satisfies the constraint (velocity-sized)
    mfem::Vector m_v_base;
    /// Work: [v; 0] and its residual (saddle-point sized); v, Z w, F(v) of the last Mult() and the
    /// w of that Mult() (velocity-sized)
    mutable mfem::Vector m_x_full, m_r_full, m_v, m_zw, m_f, m_w_last;
    /// m_f and m_w_last hold a Mult() since the last SetBase() / UpdateSizes()
    mutable bool m_have_f = false;
};

/**
 * @brief The linear solver of the trust-region step on the condensed residual: A dw = R with the
 *        condensed Krylov solve and preconditioner (CondensedSaddlePointSolver::SolveCondensed())
 */
class CondensedStepSolver : public mfem::IterativeSolver {
public:
    /// @param condensed The condensed solver whose Krylov solve and preconditioner are used
    explicit CondensedStepSolver(CondensedSaddlePointSolver& condensed);

    /// op: CondensedMechOperator::Jacobian (the trust-region step), or a SaddlePointJacobian (the
    /// driver's solves on [v; lambda], passed on to the condensed solver unchanged)
    void SetOperator(const mfem::Operator& op) override;

    /// dw = A^-1 R with the condensed solve (or the full saddle-point solve, see SetOperator()),
    /// with this solver's tolerances
    void Mult(const mfem::Vector& R, mfem::Vector& dw) const override;

private:
    /// The condensed solver (not owned)
    CondensedSaddlePointSolver& m_condensed;
    /// The last operator was a SaddlePointJacobian
    bool m_saddle = false;
};

} // namespace exaconstit::periodic
