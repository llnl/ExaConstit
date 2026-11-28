#pragma once

#include "mfem.hpp"

#include <array>
#include <functional>
#include <memory>

#include "periodic_bcs/periodic_constraints.hpp"

/**
 * @file periodic_condensation.hpp
 * @brief Solve the periodic Newton step by condensing the non-mortar velocities (theory manual
 *        §14.7): a symmetric positive definite system for any Krylov solver, with ExaConstit's
 *        usual preconditioners
 *
 * Each constraint row of \f$C_e\f$ is the multiplier of one non-mortar node in one component. The
 * velocity DOF at that node and component is the row's *slave* DOF (set \f$S\f$); everything
 * else is \f$R\f$. On the slave columns, \f$C_S = -D_S (I - N)\f$, with \f$D_S\f$ the positive
 * dual-basis diagonal and \f$N\f$ nilpotent (face rows reach edge slaves, nothing reaches face
 * slaves), so
 * \f[
 *     C_S^{-1} = -(I + N + N^2)\, D_S^{-1}, \qquad
 *     Q = E_S C_S^{-1}, \qquad Z = I - Q C_e ,
 * \f]
 * with \f$E_S\f$ the injection of the rows into their slave DOFs. \f$C_e Z = 0\f$, \f$Z\f$ keeps
 * the \f$R\f$ entries of a vector and fills the slave entries so that the constraint holds.
 *
 * The Newton step \f$J d = r\f$, \f$J = [K_e, C_e^T; C_e, 0]\f$, is then solved exactly by
 * \f[
 *     d_p = Q r_\lambda,\quad
 *     (Z^T K_e Z + \Pi_S \Delta)\, w = Z^T (r_v - K_e d_p),\quad
 *     d_v = d_p + Z w,\quad
 *     d_\lambda = Q^T (r_v - K_e d_v),
 * \f]
 * where \f$\Pi_S \Delta\f$ puts \f$\mathrm{diag}(K_e)\f$ on the slave rows (they are empty in
 * \f$Z^T K_e Z\f$; their right-hand side is zero, so \f$w_S = 0\f$). The middle system is
 * symmetric positive definite and has the size and DOF ordering of the velocity, so the user's
 * Krylov solver (CG, GMRES, MINRES, BiCGSTAB) and preconditioner apply to it:
 * - full assembly: \f$Z^T K_e Z\f$ is assembled (hypre RAP) and any hypre preconditioner is used;
 * - EA / PA, Jacobi: on \f$(Z \circ Z)^T \mathrm{diag}(K_e) + \Pi_S \Delta\f$;
 * - EA / PA, block Jacobi: on the 3x3 node blocks of the condensed matrix,
 *   \f$\tilde B_n = B_n + \sum_m D_{mn} B_m D_{mn}\f$, \f$D_{mn} =
 * \mathrm{diag}_c\,Z_{(m,c),(n,c)}\f$, from the node blocks \f$B_m\f$ of \f$K_e\f$. Each shifted
 * diagonal s of the blocks is one product with \f$W_s = Z^T \circ (P_s Z^T P_s^T)\f$ (\f$P_s\f$:
 * component c to c + s). Both Jacobi forms drop the couplings of two slave nodes fed by the same
 * mortar node that share an element (only on non-matching faces): an approximation inside the
 * preconditioner, never of the answer.
 *
 * The constraint row \f$C_e d_v = r_\lambda\f$ holds to round-off whatever the Krylov tolerance.
 * The Newton iteration, the warm start and the multipliers are the same as with the saddle-point
 * formulation (SaddlePointPreconditioner), which this class replaces when
 * `periodic_formulation = "CONDENSED"` (the default).
 */

class MechOperatorJacobiSmoother;

namespace exaconstit::periodic {

class CondensedSaddlePointSolver : public mfem::IterativeSolver {
public:
    /// The node blocks of K_e (three shifted diagonals, MechOperatorJacobiSmoother::SetupBlocks
    /// layout), current after K_e's GetGradient()
    using NodeBlocks = std::function<const mfem::Vector&()>;

    /**
     * @param constraints The periodic constraint
     * @param krylov      The Krylov solver of the condensed system (its tolerances are overwritten
     *                    by this solver's at every Mult(), so Newton's adaptive tolerance works)
     * @param prec        Full assembly: the preconditioner of the condensed matrix (any hypre
     *                    preconditioner). nullptr: EA / PA, Jacobi or block Jacobi.
     * @param node_blocks EA / PA block Jacobi: the node blocks of K_e (empty: point Jacobi)
     * @param by_vdim     Velocity true DOFs ordered byVDIM (block Jacobi layout)
     */
    CondensedSaddlePointSolver(PeriodicConstraints& constraints,
                               std::shared_ptr<mfem::IterativeSolver> krylov,
                               std::shared_ptr<mfem::Solver> prec,
                               NodeBlocks node_blocks = {},
                               bool by_vdim = false);

    /// Rebuild Q and Z after the constraint changed (mask, essential DOFs); collective
    void UpdateConstraints();

    /// op: the SaddlePointJacobian of ConstrainedMechOperator. Forms the condensed operator and
    /// sets up its preconditioner (once per Newton iteration).
    void SetOperator(const mfem::Operator& op) override;

    /// d = J^{-1} r for r, d = [v; lambda]
    void Mult(const mfem::Vector& r, mfem::Vector& d) const override;

    /// \f$Q = E_S C_S^{-1}\f$ (velocity x multiplier): \f$C_e Q = I\f$
    const mfem::HypreParMatrix& GetQ() const {
        return *m_Q;
    }

    /// \f$Z = I - Q C_e\f$ (velocity x velocity): \f$C_e Z = 0\f$
    const mfem::HypreParMatrix& GetZ() const {
        return *m_Z;
    }

    /// 1 on this rank's slave DOFs, 0 elsewhere (velocity true-DOF vector)
    const mfem::Vector& GetSlaveMask() const {
        return m_slave_mask;
    }

    /// Number of terms of the series (14.7) beyond the identity (1 for full periodicity)
    int GetSeriesLength() const {
        return m_series_length;
    }

private:
    /// \f$Z^T K_e Z + \Pi_S \Delta\f$ applied without forming it (EA / PA)
    class CondensedTangent : public mfem::Operator {
    public:
        CondensedTangent(const CondensedSaddlePointSolver& owner) : m_owner(owner) {}
        void SetTangent(const mfem::Operator& K) {
            m_K = &K;
            height = width = K.Height();
            for (mfem::Vector* v : {&m_Zx, &m_KZx}) {
                v->SetSize(height);
                v->UseDevice(true);
            }
        }
        void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

    private:
        const CondensedSaddlePointSolver& m_owner;
        const mfem::Operator* m_K = nullptr;
        mutable mfem::Vector m_Zx, m_KZx;
    };

    PeriodicConstraints& m_constraints;
    std::shared_ptr<mfem::IterativeSolver> m_krylov;
    /// Full assembly: the user's preconditioner; EA / PA: m_jacobi
    std::shared_ptr<mfem::Solver> m_prec;
    std::shared_ptr<MechOperatorJacobiSmoother> m_jacobi;
    const mfem::Operator* m_K = nullptr;
    int m_series_length = 0;

    std::unique_ptr<mfem::HypreParMatrix> m_Q, m_Qt, m_Z, m_Zt;
    /// EA / PA: W_s = Z^T o (P_s Z^T P_s^T), s = 0, 1, 2 (W_0 = Z^T squared entrywise; W_1, W_2
    /// for block Jacobi only)
    std::array<std::unique_ptr<mfem::HypreParMatrix>, 3> m_W;
    NodeBlocks m_node_blocks;
    bool m_by_vdim;
    /// The condensed node blocks (block Jacobi)
    mfem::Vector m_condensed_blocks;
    /// E_S^T: multiplier x velocity, one 1 per row at its slave DOF
    std::unique_ptr<mfem::HypreParMatrix> m_slave_selection;
    /// Full assembly: Z^T K_e Z + Pi_S Delta
    std::unique_ptr<mfem::HypreParMatrix> m_A_full;
    CondensedTangent m_A_operator;

    mfem::Vector m_slave_mask;
    /// Pi_S Delta: diag(K_e) on the slave DOFs, 0 elsewhere
    mfem::Vector m_slave_diag;
    mfem::Vector m_diag_K;
    mutable mfem::Vector m_r_v, m_r_lambda, m_d_v, m_d_lambda, m_d_p, m_work, m_rhs, m_w;
};

} // namespace exaconstit::periodic
