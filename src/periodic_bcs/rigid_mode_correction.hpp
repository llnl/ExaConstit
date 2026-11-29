#pragma once

#include "mfem.hpp"

#include <vector>

/**
 * @file rigid_mode_correction.hpp
 * @brief Coarse correction with the rigid body modes around a preconditioner (theory manual
 *        §14.8)
 *
 * A periodic box with periodicity in only some components is held against rigid motion by a few
 * pinned corner nodes. The rigid body modes are then near-null modes of the condensed stiffness:
 * their energy is that of the few pinned nodes. Point-wise preconditioners (Jacobi, block Jacobi)
 * cannot represent them, and AMG represents them only approximately, so the Krylov solver spends
 * many iterations on them. This class adds the exact Galerkin correction on the span of the modes
 * T:
 * \f[
 *     M = P + (I - P A)\, B\, (I - A P), \qquad P = T\, (T^T A T)^{+}\, T^T,
 * \f]
 * the balanced (deflation-type) form. With A and B symmetric positive definite, M is symmetric
 * positive definite, and the effective condition number of M A is not larger than that of B A
 * (Tang, Nabben, Vuik and Erlangga 2009). A T is stored once per operator, so each application
 * costs one application of B, vector updates with the 2k stored vectors, and two global reductions
 * of k values (k <= 6); no extra product with A.
 */

namespace exaconstit::periodic {

class RigidModeCorrection : public mfem::Solver {
public:
    /// Eigenvalues of the (normalized) coarse matrix below this fraction of the largest are dropped
    /// (modes the constraints remove entirely)
    static constexpr double COARSE_DROP_TOLERANCE = 1.0e-12;

    /**
     * @param comm  Communicator of the operator's rows
     * @param modes The coarse vectors T (true-DOF vectors, zero on DOFs the solve does not change,
     *              e.g. essential DOFs). They are normalized here.
     */
    RigidModeCorrection(MPI_Comm comm, std::vector<mfem::Vector> modes);

    /// The preconditioner B (not owned); call before SetOperator()
    void SetPreconditioner(mfem::Solver& B) {
        m_B = &B;
    }

    /// Computes A T and the coarse matrix (collective) and passes A on to B
    void SetOperator(const mfem::Operator& A) override;

    void Mult(const mfem::Vector& r, mfem::Vector& y) const override;

    /// Number of coarse modes kept by the last SetOperator()
    int NumKeptModes() const {
        return m_kept;
    }

    /**
     * @brief The six rigid body modes of a vector field, on the selected true DOFs
     *
     * Translations along x, y, z and rotations about axes through the centroid of the nodes.
     *
     * @param coords   Reference coordinates as a true-DOF vector of the velocity space
     * @param select   1 on the true DOFs the modes may use, 0 elsewhere
     * @param by_vdim  DOF ordering of the space
     * @param comm     Communicator of the space
     */
    static std::vector<mfem::Vector> RigidBodyModes(const mfem::Vector& coords,
                                                    const mfem::Vector& select,
                                                    bool by_vdim,
                                                    MPI_Comm comm);

private:
    /// x_i = T_i . v for every mode (one global reduction)
    void Project(const std::vector<mfem::Vector>& basis, const mfem::Vector& v, double* x) const;

    MPI_Comm m_comm;
    mfem::Solver* m_B = nullptr;
    std::vector<mfem::Vector> m_T, m_AT;
    /// Pseudo-inverse of T^T A T (k x k, host)
    mfem::DenseMatrix m_E_pinv;
    int m_kept = 0;
    mutable mfem::Vector m_r1;
};

} // namespace exaconstit::periodic
