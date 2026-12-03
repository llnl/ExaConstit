#pragma once

#include "mfem.hpp"

#include <cstddef>
#include <memory>

#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/periodic_constraints.hpp"
#include "periodic_bcs/rigid_mode_correction.hpp"

/**
 * @file saddle_point_preconditioner.hpp
 * @brief Preconditioner for the periodic saddle-point Jacobian (theory manual §13.3)
 *
 * The Jacobian of ConstrainedMechOperator (SaddlePointJacobian) is
 * \f[
 *     J = \begin{bmatrix} K_e & C_e^T \\ C_e & 0 \end{bmatrix},
 * \f]
 * with \f$K_e\f$ the material tangent stiffness (only the box corners and the `velocity_bcs` DOFs
 * eliminated) and \f$C_e\f$ the mortar constraint. Both blocks of the preconditioner use the
 * diagonal approximation of the dual Schur complement,
 * \f[
 *     \hat S = \mathrm{diag}\big( C_e \, \mathrm{diag}(K_e)^{-1} C_e^T \big),
 *     \qquad \hat S_{ii} = \sum_j (C_e)_{ij}^2 / (K_e)_{jj},
 * \f]
 * computed as one product of the entrywise-squared copy of \f$C_e\f$ with
 * \f$1/\mathrm{diag}(K_e)\f$ (no Schur matrix is formed).
 *
 * **Why the velocity block is augmented.** \f$K_e\f$ alone describes a box held only at its
 * corners: its soft, long-wave modes are held by the periodic constraint, which a preconditioner
 * of \f$K_e\f$ never sees. AMG and the other hypre preconditioners then approximate \f$K_e^{-1}\f$
 * badly in exactly the modes that matter, and the Krylov solver stagnates. With full assembly the
 * velocity block preconditioner is therefore built for the augmented matrix
 * \f[
 *     K_\gamma = K_e + \gamma\, C_e^T \hat S^{-1} C_e ,
 * \f]
 * which contains the constraint coupling (opposite faces are connected in its graph). Weighting by
 * \f$\hat S^{-1}\f$ gives the added term the local scale of \f$K_e\f$, so the dimensionless
 * \f$\gamma\f$ does not depend on the length unit, the material stiffness or the element size
 * (graded meshes). For PA / EA assembly, without a matrix, \f$\gamma = 0\f$ (the ExaConstit Jacobi
 * preconditioners of \f$K_e\f$ already work there).
 *
 * **MINRES: block diagonal, symmetric positive definite** (Golub, Greif and Varah 2005)
 * \f[
 *     P = \mathrm{diag}\big( M(K_\gamma),\; \hat S / \gamma \big)
 *     \quad (\hat S \text{ for } \gamma = 0).
 * \f]
 *
 * **GMRES: augmented-Lagrangian block triangular.** With
 * \f$T = [I, \gamma C_e^T \hat S^{-1}; 0, I]\f$, \f$T J\f$ is the augmented Jacobian
 * \f$[K_\gamma, C_e^T; C_e, 0]\f$ (same solution, as the \f$C_e\f$ rows hold exactly). Its block
 * upper-triangular preconditioner \f$[K_\gamma, C_e^T; 0, -S_\gamma]\f$ has the Schur complement
 * \f$S_\gamma^{-1} = S_0^{-1} + \gamma \hat S^{-1}\f$ (Sherman-Morrison,
 * \f$S_0 = C_e K_e^{-1} C_e^T\f$), approximated by \f$(1+\gamma)\hat S^{-1}\f$; the approximation
 * error is only the \f$S_0^{-1} - \hat S^{-1}\f$ part, relatively \f$O(1/\gamma)\f$
 * (Benzi and Olshanskii 2006). The applied preconditioner is \f$P^{-1} T\f$:
 * \f[
 *     y_\lambda = -(1+\gamma)\, \hat S^{-1} x_\lambda, \qquad
 *     y_v = M^{-1}(K_\gamma)\,\big( x_v + (1 + 2\gamma)\, C_e^T \hat S^{-1} x_\lambda \big).
 * \f]
 * With exact blocks and \f$\gamma = 0\f$ this is the classical triangular preconditioner (one
 * eigenvalue, GMRES in two iterations; Murphy, Golub and Wathen 2000).
 *
 * SetOperator() (called by the Krylov solver with the block Jacobian at every Newton iteration)
 * recomputes \f$\hat S\f$ from \f$\mathrm{diag}(K_e)\f$ (`Operator::AssembleDiagonal`), forms
 * \f$K_\gamma\f$ (hypre products on the boundary-sized \f$C_e\f$, one sum with \f$K_e\f$) and
 * hands it to ExaConstit's preconditioner of choice (AMG, ILU, L1GS, Chebyshev, Jacobi), wrapped in
 * the rigid-mode coarse correction (RigidModeCorrection, theory manual §14.8), which plays the
 * role of \f$M(K_\gamma)\f$ above. All
 * entry edits run as device kernels on hypre's memory. Memory: \f$K_\gamma\f$ is one extra matrix
 * of the size of \f$K_e\f$ (plus the small \f$C_e^T \hat S^{-1} C_e\f$).
 */

namespace exaconstit::periodic {

/**
 * @brief Block preconditioner of the periodic saddle-point Jacobian (see the file documentation)
 */
class SaddlePointPreconditioner : public mfem::Solver {
public:
    /// Default augmentation weight: best overall in a study on a periodic FCC RVE (fewest Krylov
    /// iterations for AMG, ILU, L1GS and Chebyshev, about neutral for Jacobi)
    static constexpr double DEFAULT_GAMMA = 3.0;

    /**
     * @param constraints      The periodic constraint (provides C_e)
     * @param tangent_prec     Preconditioner of the velocity block (ExaConstit's J_prec)
     * @param upper_triangular Block upper-triangular form (for GMRES; not symmetric) instead of
     *                         block diagonal (for MINRES)
     * @param gamma            Augmentation weight (dimensionless); used only when the tangent is
     *                         a HypreParMatrix (full assembly); 0 switches the augmentation off
     */
    SaddlePointPreconditioner(PeriodicConstraints& constraints,
                              std::shared_ptr<mfem::Solver> tangent_prec,
                              bool upper_triangular = false,
                              double gamma = DEFAULT_GAMMA);

    /// Rebuild the copies of C_e and the sizes after the constraint rows changed
    void UpdateConstraints();

    /// Set up both blocks from the Jacobian (a SaddlePointJacobian)
    void SetOperator(const mfem::Operator& op) override;

    /// y = P^{-1} x
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

    /// Full assembly from the local gradient: assemble K_e here, only to form K_gamma (see
    /// DeferredGradient)
    void SetDeferredGradient(DeferredGradient deferred) {
        m_deferred = std::move(deferred);
    }

    /// The augmentation weight in use for the current operator (0 without augmentation)
    double GetActiveGamma() const {
        return m_active_gamma;
    }

    /// Bytes held on this rank, without K_gamma and the rigid-mode correction: the copies of C_e
    /// (squared, transposed), the diagonals and work vectors (memory diagnostics)
    std::size_t MemoryBytes() const;

    /// Bytes of K_gamma (full assembly; 0 otherwise). With the deferred full assembly (the default
    /// for FULL) it takes the place of K, which is then never kept; given an assembled K, both
    /// exist.
    std::size_t TangentMatrixBytes() const {
        return MatrixBytes(m_K_gamma.get());
    }

    /// Bytes of the rigid-mode correction (RigidModeCorrection::MemoryBytes())
    std::size_t RigidModeBytes() const {
        return m_rigid ? m_rigid->MemoryBytes() : 0;
    }

    /// Rigid body modes the coarse correction (§14.8) kept, after SetOperator() (0 to 6)
    int NumRigidModes() const {
        return m_rigid ? m_rigid->NumKeptModes() : 0;
    }

private:
    PeriodicConstraints& m_constraints;
    /// The velocity-block preconditioner M (ExaConstit's J_prec, or PeriodicAMGF)
    std::shared_ptr<mfem::Solver> m_tangent_prec;
    /// Rigid-mode coarse correction around m_tangent_prec (theory manual §14.8)
    std::unique_ptr<RigidModeCorrection> m_rigid;
    /// Entrywise square of C_e
    std::unique_ptr<mfem::HypreParMatrix> m_C_squared;
    /// C_e^T (for C_e^T S^-1 C_e)
    std::unique_ptr<mfem::HypreParMatrix> m_C_transpose;
    DeferredGradient m_deferred;
    /// K_gamma = K_e + gamma C_e^T S^-1 C_e (full assembly only; K_e itself when gamma = 0 with the
    /// deferred gradient)
    std::unique_ptr<mfem::HypreParMatrix> m_K_gamma;
    /// 1 / S_ii (multiplier-sized)
    mfem::Vector m_inv_schur_diag;
    /// Work vectors: the velocity block in and out of the velocity-block preconditioner (m_work_v
    /// also holds 1 / diag(K_e) during SetOperator()), and S^-1 x_lambda
    mutable mfem::Vector m_work_v, m_work_v_out, m_work_lambda;
    /// Number of velocity true DOFs (the offset of the multiplier block)
    int m_num_v = 0;
    /// Block upper-triangular form (GMRES) instead of block diagonal (MINRES)
    bool m_upper_triangular = false;
    /// The augmentation weight asked for (`periodic_augmentation`)
    double m_gamma = DEFAULT_GAMMA;
    /// The weight in use for the current operator (GetActiveGamma())
    double m_active_gamma = 0.0;
};

} // namespace exaconstit::periodic
