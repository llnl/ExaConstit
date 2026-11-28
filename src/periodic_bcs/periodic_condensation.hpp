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
 * Periodicity makes the velocity of each non-mortar node a function of the mortar side (a copy on
 * matching faces, a weighted average on non-matching ones). Computing those velocities from the
 * constraint instead of solving for them leaves an ordinary stiffness problem without multipliers.
 *
 * Each constraint row of \f$C_e\f$ is the multiplier of one non-mortar node in one component. The
 * velocity DOF at that node and component is the row's *slave* DOF (set \f$S\f$); everything
 * else is \f$R\f$. On the slave columns, \f$C_S = -D_S (I - N)\f$, with \f$D_S\f$ the positive
 * dual-basis diagonal and \f$N\f$ nilpotent (face rows reach edge slaves, nothing reaches face
 * slaves), so, with \f$E_S\f$ the injection of the rows into their slave DOFs,
 * \f[
 *     C_S^{-1} = -(I + N)\, D_S^{-1}, \qquad Y = C_S^{-1} C_R, \qquad
 *     Q = E_S C_S^{-1}, \qquad Z = \Pi_R - E_S Y
 * \f]
 * (\f$C_R\f$: the kept columns of \f$C_e\f$; \f$\Pi_R\f$: the identity on the kept DOFs; this
 * is \f$I - Q C_e\f$, since the slave columns of \f$C_S^{-1} C_e\f$ are the identity).
 * \f[
 * \f]
 * \f$C_e Z = 0\f$: Z keeps the \f$R\f$ entries of a vector and fills the slave entries so that the
 * constraint holds. Only \f$E_S^T\f$, \f$C_S^{-1}\f$, \f$Y\f$ and the Jacobi weights are
 * stored, each with one row per constraint; Z and Q are applied in factored form.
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
 * - full assembly: \f$Z^T K_e Z\f$ is assembled (hypre RAP, Z built for it only) and any hypre
 *   preconditioner is used;
 * - EA / PA, Jacobi: on \f$(Z \circ Z)^T \mathrm{diag}(K_e) + \Pi_S \Delta\f$;
 * - EA / PA, block Jacobi: on the 3x3 node blocks of the condensed matrix,
 *   \f$\tilde B_n = B_n + \sum_m G_{mn} B_m G_{mn}\f$, \f$G_{mn} = \mathrm{diag}_c\,
 *   Z_{(m,c),(n,c)}\f$, from the node blocks \f$B_m\f$ of \f$K_e\f$. The off-node part of
 *   shifted diagonal s is one product with \f$V_s^T\f$, \f$V_s = Y \circ (R_s Y P_s^T)\f$
 *   (\f$P_s\f$: component c to c + s within a node; \f$R_s\f$ pairs the rows of the slaves
 *   (m, c) and (m, c + s)).
 * Both Jacobi forms drop the couplings of two slave nodes fed by the same mortar node that share an
 * element (non-matching faces, or a box one element thick): an approximation inside the
 * preconditioner, never of the answer. Theory manual §14.7 has the derivation.
 *
 * The constraint row \f$C_e d_v = r_\lambda\f$ holds to round-off whatever the Krylov tolerance.
 * The Newton iteration, the warm start and the multipliers are the same as with the saddle-point
 * formulation (SaddlePointPreconditioner), which this class replaces when
 * `periodic_formulation = "CONDENSED"` (the default). Assumes a conforming mesh, on which the
 * three components of a node are true DOFs of one rank.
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

    /// The constraint changed (mask, essential DOFs): rebuild at the next SetOperator()
    void UpdateConstraints();

    /// Build C_S^-1 and Y from the current constraint, if it changed (collective; SetOperator()
    /// calls it, so only direct users of the Apply* methods need to)
    void Setup();

    /// op: the SaddlePointJacobian of ConstrainedMechOperator. Forms the condensed operator and
    /// sets up its preconditioner (once per Newton iteration).
    void SetOperator(const mfem::Operator& op) override;

    /// d = J^{-1} r for r, d = [v; lambda]
    void Mult(const mfem::Vector& r, mfem::Vector& d) const override;

    /// x = Q y, \f$Q = E_S C_S^{-1}\f$ (multiplier -> velocity): \f$C_e Q = I\f$
    void ApplyQ(const mfem::Vector& y, mfem::Vector& x) const;
    /// y = Q^T x
    void ApplyQt(const mfem::Vector& x, mfem::Vector& y) const;
    /// y = Z x, \f$Z = \Pi_R - E_S Y\f$, \f$Y = C_S^{-1} C_R\f$: \f$C_e Z = 0\f$
    void ApplyZ(const mfem::Vector& x, mfem::Vector& y) const;
    /// y = Z^T x
    void ApplyZt(const mfem::Vector& x, mfem::Vector& y) const;

    /// 1 on this rank's slave DOFs, 0 elsewhere (velocity true-DOF vector)
    const mfem::Vector& GetSlaveMask() const {
        return m_slave_mask;
    }

    /// EA / PA after SetOperator(): the condensed node blocks (block Jacobi; three shifted
    /// diagonals) or the condensed diagonal (point Jacobi) the preconditioner was built from
    const mfem::Vector& GetCondensedBlocks() const {
        return m_condensed_blocks;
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

    /// y = Pi_R x (the kept entries of x, zero on the slaves)
    void KeepEntries(const mfem::Vector& x, mfem::Vector& y) const;

    /// Shifted diagonal s of the condensed node blocks (s = 0: the diagonal) from that of K_e
    void CondensedDiagonal(int shift, const mfem::Vector& t, mfem::Vector& t_condensed) const;

    bool m_built = false;
    /// \f$C_S^{-1}\f$ and its transpose (constraint rows x constraint rows)
    std::unique_ptr<mfem::HypreParMatrix> m_CS_inv, m_CS_inv_T;
    /// \f$Y = C_S^{-1} C_R\f$, the kept columns only (constraint rows x velocity)
    std::unique_ptr<mfem::HypreParMatrix> m_Y;
    /// \f$\Pi_R\f$: identity on the kept DOFs, no entries on the slaves (full assembly's Z)
    std::unique_ptr<mfem::HypreParMatrix> m_Pi_R;
    /// EA / PA: Jacobi weights \f$V_s = Y \circ (R_s Y P_s^T)\f$, s = 0, 1, 2 (constraint rows x
    /// velocity; V_1, V_2 for block Jacobi only)
    std::array<std::unique_ptr<mfem::HypreParMatrix>, 3> m_V;
    /// m_keep_mask[s] at (n, c): 1 if neither (n, c) nor (n, c + s) is a slave DOF
    std::array<mfem::Vector, 3> m_keep_mask;
    NodeBlocks m_node_blocks;
    bool m_by_vdim;
    /// The condensed node blocks (block Jacobi) or diagonal (Jacobi)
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
    mutable mfem::Vector m_work_lambda, m_work_lambda2;
};

} // namespace exaconstit::periodic
