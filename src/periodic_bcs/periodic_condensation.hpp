#pragma once

#include "mfem.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <memory>

#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/periodic_constraints.hpp"
#include "periodic_bcs/rigid_mode_correction.hpp"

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
 * velocity DOF at that node and component is the row's own *non-mortar DOF* (the set
 * \f$\mathcal{N}\f$: the non-mortar DOFs that carry a multiplier); everything else is \f$R\f$. On
 * the non-mortar columns, \f$C_{\mathcal{N}} = -D_{\mathcal{N}} (I - L)\f$, with
 * \f$D_{\mathcal{N}}\f$ the positive dual-basis diagonal and \f$L\f$ nilpotent (face rows reach
 * edge non-mortar DOFs, nothing reaches face non-mortar DOFs), so, with \f$E_{\mathcal{N}}\f$ the
 * injection of the rows into their non-mortar DOFs,
 * \f[
 *     C_{\mathcal{N}}^{-1} = -(I + L)\, D_{\mathcal{N}}^{-1}, \qquad Y = C_{\mathcal{N}}^{-1} C_R,
 * \qquad Q = E_{\mathcal{N}} C_{\mathcal{N}}^{-1}, \qquad Z = \Pi_R - E_{\mathcal{N}} Y
 * \f]
 * (\f$C_R\f$: the kept columns of \f$C_e\f$; \f$\Pi_R\f$: the identity on the kept DOFs; this
 * is \f$I - Q C_e\f$, since the non-mortar columns of \f$C_{\mathcal{N}}^{-1} C_e\f$ are the
 * identity).
 *
 * \f$C_e Z = 0\f$: Z keeps the \f$R\f$ entries of a vector and fills the non-mortar entries so that
 * the constraint holds. Only \f$E_{\mathcal{N}}^T\f$, \f$C_{\mathcal{N}}^{-1}\f$, \f$Y\f$ and the
 * Jacobi weights are stored, each with one row per constraint; Z and Q are applied in factored
 * form.
 *
 * The Newton step \f$J d = r\f$, \f$J = [K_e, C_e^T; C_e, 0]\f$, is then solved exactly by
 * \f[
 *     d_p = Q r_\lambda,\quad
 *     (Z^T K_e Z + \Pi_{\mathcal{N}} \Delta)\, w = Z^T (r_v - K_e d_p),\quad
 *     d_v = d_p + Z w,\quad
 *     d_\lambda = Q^T (r_v - K_e d_v),
 * \f]
 * where \f$\Pi_{\mathcal{N}} \Delta\f$ puts \f$\mathrm{diag}(K_e)\f$ on the non-mortar rows (they
 * are empty in
 * \f$Z^T K_e Z\f$; their right-hand side is zero, so \f$w_{\mathcal{N}} = 0\f$). The middle system
 * is symmetric positive definite and has the size and DOF ordering of the velocity, so the user's
 * Krylov solver (CG, GMRES, MINRES, BiCGSTAB) and preconditioner apply to it:
 * - full assembly: \f$Z^T K_e Z\f$ is assembled (hypre RAP, Z built for it only) and any hypre
 *   preconditioner is used;
 * - EA / PA, Jacobi: on \f$(Z \circ Z)^T \mathrm{diag}(K_e) + \Pi_{\mathcal{N}} \Delta\f$;
 * - EA / PA, block Jacobi: on the 3x3 node blocks of the condensed matrix,
 *   \f$\tilde B_n = B_n + \sum_m G_{mn} B_m G_{mn}\f$, \f$G_{mn} = \mathrm{diag}_c\,
 *   Z_{(m,c),(n,c)}\f$, from the node blocks \f$B_m\f$ of \f$K_e\f$. The off-node part of
 *   shifted diagonal s is one product with \f$V_s^T\f$, \f$V_s = Y \circ (R_s Y P_s^T)\f$
 *   (\f$P_s\f$: component c to c + s within a node; \f$R_s\f$ pairs the rows of the non-mortar DOFs
 *   (m, c) and (m, c + s)).
 * Both Jacobi forms drop the couplings of two non-mortar nodes fed by the same mortar node that
 * share an element (non-matching faces, or a box one element thick): an approximation inside the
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

/**
 * @brief The Newton step of the periodic saddle-point system, solved exactly by condensing the
 *        non-mortar velocities (the default formulation; see the file documentation)
 */
class CondensedSaddlePointSolver : public mfem::IterativeSolver {
public:
    /// The node blocks of K_e (three shifted diagonals, MechOperatorJacobiSmoother::SetupBlocks
    /// layout), current after K_e's GetGradient()
    using NodeBlocks = std::function<const mfem::Vector&()>;

    /// Use the local gradient for the full-assembly condensed matrix (see DeferredGradient)
    void SetDeferredGradient(DeferredGradient deferred) {
        m_deferred = std::move(deferred);
    }

    /**
     * @param constraints The periodic constraint
     * @param krylov      The Krylov solver of the condensed system (its tolerances are overwritten
     *                    by this solver's at every Mult(), so Newton's adaptive tolerance works)
     * @param prec        Full assembly: the preconditioner of the condensed matrix (any hypre
     *                    preconditioner). nullptr: EA / PA, Jacobi or block Jacobi.
     * @param node_blocks EA / PA block Jacobi: the node blocks of K_e (empty: point Jacobi)
     *
     * The velocity DOF ordering (block Jacobi layout, rigid modes) is that of the constraints'
     * velocity space (PeriodicConstraints::VelocityByVDim()).
     */
    CondensedSaddlePointSolver(PeriodicConstraints& constraints,
                               std::shared_ptr<mfem::IterativeSolver> krylov,
                               std::shared_ptr<mfem::Solver> prec,
                               NodeBlocks node_blocks = {});

    /// The constraint changed (mask, essential DOFs): rebuild at the next SetOperator()
    void UpdateConstraints();

    /// Build C_nm^-1 and Y from the current constraint, if it changed (collective; SetOperator()
    /// calls it, so only direct users of the Apply* methods need to)
    void Setup();

    /// op: the SaddlePointJacobian of ConstrainedMechOperator. Forms the condensed operator and
    /// sets up its preconditioner (once per Newton iteration).
    void SetOperator(const mfem::Operator& op) override;

    /// d = J^{-1} r for r, d = [v; lambda]
    void Mult(const mfem::Vector& r, mfem::Vector& d) const override;

    /// w = A^{-1} rhs for the condensed matrix A of the last SetOperator() (velocity-sized; the
    /// middle solve of Mult(), with this solver's tolerances). Used by the trust-region solver on
    /// the condensed residual (CondensedMechOperator).
    void SolveCondensed(const mfem::Vector& rhs, mfem::Vector& w) const;

    /// x = Q y, \f$Q = E_{\mathcal{N}} C_{\mathcal{N}}^{-1}\f$ (multiplier -> velocity): \f$C_e Q =
    /// I\f$
    void ApplyQ(const mfem::Vector& y, mfem::Vector& x) const;
    /// y = Q^T x
    void ApplyQt(const mfem::Vector& x, mfem::Vector& y) const;
    /// y = Z x, \f$Z = \Pi_R - E_{\mathcal{N}} Y\f$, \f$Y = C_{\mathcal{N}}^{-1} C_R\f$: \f$C_e Z =
    /// 0\f$
    void ApplyZ(const mfem::Vector& x, mfem::Vector& y) const;
    /// y = Z^T x
    void ApplyZt(const mfem::Vector& x, mfem::Vector& y) const;

    /// 1 on this rank's non-mortar DOFs, 0 elsewhere (velocity true-DOF vector); empty on a rank
    /// without non-mortar DOFs (all 0)
    const mfem::Vector& GetNonmortarMask() const {
        return m_nonmortar_mask;
    }

    /// EA / PA after SetOperator(): the condensed node blocks (block Jacobi; three shifted
    /// diagonals) or the condensed diagonal (point Jacobi) the preconditioner was built from
    const mfem::Vector& GetCondensedBlocks() const {
        return m_condensed_blocks;
    }

    /// Rigid body modes the coarse correction (§14.8) kept, after Setup() (0 to 6)
    int NumRigidModes() const {
        return m_rigid ? m_rigid->NumKeptModes() : 0;
    }

    /**
     * @brief Bytes held on this rank, without the condensed matrix and the rigid-mode correction
     *        (memory diagnostics)
     *
     * Q, Y, Pi_R, the Jacobi weights, the selection E_nm (constraint-row sized), and the
     * velocity-sized vectors: the non-mortar mask (ranks with non-mortar DOFs), the five work
     * vectors of Mult() (after its first call) and, for EA / PA, the condensed diagonal or node
     * blocks (1 or 3) and Pi_nm Delta, the two masks of block Jacobi (both on ranks with
     * non-mortar DOFs only) and the condensed operator's two work vectors.
     */
    std::size_t MemoryBytes() const;

    /// Bytes of the condensed matrix Z^T K_e Z + Pi_nm Delta (full assembly; 0 otherwise). With the
    /// deferred full assembly (the default for FULL) it takes the place of K, which is then never
    /// formed; given an assembled K, both exist.
    std::size_t CondensedMatrixBytes() const;

    /// Bytes of the rigid-mode correction (RigidModeCorrection::MemoryBytes(); 0 before Setup())
    std::size_t RigidModeBytes() const {
        return m_rigid ? m_rigid->MemoryBytes() : 0;
    }

    /// Number of terms of the series (14.7) beyond the identity (1 for full periodicity)
    int GetSeriesLength() const {
        return m_series_length;
    }

private:
    /// \f$Z^T K_e Z + \Pi_{\mathcal{N}} \Delta\f$ applied without forming it (EA / PA)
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
        /// Bytes of the two work vectors
        std::size_t MemoryBytes() const {
            return VectorBytes(m_Zx) + VectorBytes(m_KZx);
        }

    private:
        const CondensedSaddlePointSolver& m_owner;
        const mfem::Operator* m_K = nullptr;
        mutable mfem::Vector m_Zx, m_KZx;
    };

    PeriodicConstraints& m_constraints;
    /// The user's Krylov solver (ExaConstit's J_solver), run on the condensed system
    std::shared_ptr<mfem::IterativeSolver> m_krylov;
    /// Full assembly: the user's preconditioner; EA / PA: m_jacobi
    std::shared_ptr<mfem::Solver> m_prec;
    /// EA / PA: Jacobi or block Jacobi of the condensed diagonal / node blocks
    std::shared_ptr<MechOperatorJacobiSmoother> m_jacobi;
    /// Coarse correction with the rigid body modes around m_prec or m_jacobi (§14.8)
    std::unique_ptr<RigidModeCorrection> m_rigid;
    /// K_e of the current Newton iteration (the velocity block of the saddle-point Jacobian)
    const mfem::Operator* m_K = nullptr;
    /// Number of powers of L in the finite series \f$(I - L)^{-1} = I + L + \dots\f$ (0 when
    /// L = 0, 1 for the face / edge / corner hierarchy)
    int m_series_length = 0;

    /// Pi_nm Delta (nonmortar_diag: diag(K_e) on the non-mortar DOFs; empty on a rank without
    /// them) on the non-mortar rows of m_A_full (in place when the diagonal entries exist)
    void AddNonmortarDiagonal(const mfem::Vector& nonmortar_diag);

    DeferredGradient m_deferred;

    /// y = Pi_R x (the kept entries of x, zero on the non-mortar DOFs)
    void KeepEntries(const mfem::Vector& x, mfem::Vector& y) const;

    /// Shifted diagonal s of the condensed node blocks (s = 0: the diagonal) from that of K_e
    void CondensedDiagonal(int shift, const mfem::Vector& t, mfem::Vector& t_condensed) const;

    /// The constraint-sized matrices below exist for the current constraint rows
    bool m_built = false;
    /// \f$C_{\mathcal{N}}^{-1}\f$ and its transpose (constraint rows x constraint rows)
    std::unique_ptr<mfem::HypreParMatrix> m_Cnm_inv, m_Cnm_inv_T;
    /// \f$Y = C_{\mathcal{N}}^{-1} C_R\f$, the kept columns only (constraint rows x velocity)
    std::unique_ptr<mfem::HypreParMatrix> m_Y;
    /// \f$\Pi_R\f$: identity on the kept DOFs, no entries on the non-mortar DOFs
    /// (full assembly's Z)
    std::unique_ptr<mfem::HypreParMatrix> m_Pi_R;
    /// EA / PA: Jacobi weights \f$V_s = Y \circ (R_s Y P_s^T)\f$, s = 0, 1, 2
    /// (constraint rows x velocity; V_1, V_2 for block Jacobi only)
    std::array<std::unique_ptr<mfem::HypreParMatrix>, 3> m_V;
    /// EA / PA block Jacobi, ranks with non-mortar DOFs: m_keep_mask[s - 1] at (n, c) is 1 if
    /// neither (n, c) nor (n, c + s) is a non-mortar DOF, s = 1, 2 (empty otherwise: s = 0 is
    /// 1 - mask, and without non-mortar DOFs every entry is 1)
    std::array<mfem::Vector, 2> m_keep_mask;
    /// EA / PA block Jacobi: the node blocks of K_e (empty otherwise)
    NodeBlocks m_node_blocks;
    /// Velocity true DOFs ordered byVDIM (from the constraints)
    bool m_by_vdim;
    /// The condensed node blocks (block Jacobi) or diagonal (Jacobi)
    mfem::Vector m_condensed_blocks;
    /// E_nm^T: multiplier x velocity, one 1 per row at its non-mortar DOF
    std::unique_ptr<mfem::HypreParMatrix> m_nonmortar_selection;
    /// Full assembly: Z^T K_e Z + Pi_nm Delta
    std::unique_ptr<mfem::HypreParMatrix> m_A_full;
    /// EA / PA: the condensed matrix applied in factored form, Z^T K_e Z + Pi_nm Delta
    CondensedTangent m_A_operator;

    /// 1 on the non-mortar DOFs, 0 elsewhere (velocity-sized); empty on a rank without non-mortar
    /// DOFs, where the kernels use 0
    mfem::Vector m_nonmortar_mask;
    /// EA / PA: Pi_nm Delta, diag(K_e) on the non-mortar DOFs, 0 elsewhere (velocity-sized); empty
    /// on a rank without non-mortar DOFs (no term) and for full assembly (added to m_A_full)
    mfem::Vector m_nonmortar_diag;
    /// Reduction workspace of AddNonmortarDiagonal()
    mfem::Array<int> m_count_work;
    /// Work of Mult(), sized at its first call: the blocks of the residual, d_lambda, d_p, the
    /// condensed right-hand side and solution w, and m_work (r_v - K d_p, then d_v)
    /// (velocity- or multiplier-sized, as their names say)
    mutable mfem::Vector m_r_v, m_r_lambda, m_d_lambda, m_d_p, m_work, m_rhs, m_w;
    mutable mfem::Vector m_work_lambda, m_work_lambda2;
};

} // namespace exaconstit::periodic
