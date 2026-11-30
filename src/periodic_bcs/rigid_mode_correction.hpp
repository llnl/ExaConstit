#pragma once

#include "mfem.hpp"

#include <memory>
#include <vector>

/**
 * @file rigid_mode_correction.hpp
 * @brief Coarse correction with the rigid body modes around a preconditioner (theory manual
 *        §14.8)
 *
 * A periodic box with periodicity in only some components is held against rigid motion by a few
 * pinned corner nodes (§12.3). The rigid body modes (three translations, three rotations) are then
 * near-null modes of the condensed stiffness: moving the whole box costs only the energy of the few
 * pinned nodes. Point-wise preconditioners (Jacobi, block Jacobi) cannot represent such a
 * box-wide motion, and AMG represents it only approximately, so the Krylov solver spends many
 * iterations on it. This class solves exactly for the rigid part of every residual and leaves the
 * rest to the preconditioner B:
 * \f[
 *     M = P + (I - P A)\, B\, (I - A P), \qquad P = T\, (T^T A T)^{-1}\, T^T,
 * \f]
 * with the modes as the columns of T. P r is the rigid motion that best fits the error of r in
 * the energy norm. With A and B symmetric positive definite, M is symmetric positive definite
 * and the effective condition number of M A is not larger than that of B A (Tang, Nabben, Vuik
 * and Erlangga 2009; theory manual §14.8).
 *
 * A is assumed symmetric: the application uses T^T A = (A T)^T, and T^T A T is symmetrized. With a
 * non-symmetric tangent (GMRES on the saddle point) M stays a valid preconditioner, but it is then
 * not exact on span T.
 *
 * T is orthonormalized once at construction; modes the selection removes (zero columns) or that
 * depend on the others are dropped there, so T^T A T is symmetric positive definite and is
 * inverted by LU. A T is stored once per operator, so an application costs one application of B,
 * vector updates with the 2k stored vectors, and two global reductions of k values (k <= 6); no
 * extra product with A.
 */

namespace exaconstit::periodic {

class PeriodicConstraints;

class RigidModeCorrection : public mfem::Solver {
public:
    /// Largest number of coarse modes (the rigid body modes of a 3D body)
    static constexpr int MAX_MODES = 6;
    /// A mode whose norm after orthogonalization against the kept ones falls below this fraction
    /// of its norm before is dropped (it is zero or depends on the kept modes)
    static constexpr double MODE_DROP_TOLERANCE = 1.0e-8;

    /**
     * @param comm  Communicator of the operator's rows
     * @param modes The coarse vectors (at most MAX_MODES true-DOF vectors, zero on DOFs the solve
     *              does not change, e.g. essential DOFs). They are orthonormalized here, and the
     *              ones without a direction of their own are dropped (collective).
     */
    RigidModeCorrection(MPI_Comm comm, std::vector<mfem::Vector> modes);

    /**
     * @brief The correction with the rigid body modes of the constraints' velocity space
     *
     * @param constraints The periodic constraint (reference coordinates and DOF ordering)
     * @param select      1 on the velocity true DOFs the modes may use, 0 elsewhere
     */
    static std::unique_ptr<RigidModeCorrection> ForConstraints(
        const PeriodicConstraints& constraints, const mfem::Vector& select);

    /// The preconditioner B (not owned); call before SetOperator(). B always starts from zero.
    void SetPreconditioner(mfem::Solver& B) {
        m_B = &B;
        B.iterative_mode = false;
    }

    /// Computes A T and the coarse matrix T^T A T (collective) and passes A on to B
    void SetOperator(const mfem::Operator& A) override;

    /// y = M r (collective: two global reductions of NumKeptModes() values)
    void Mult(const mfem::Vector& r, mfem::Vector& y) const override;

    /// Number of coarse modes kept at construction (0 to MAX_MODES)
    int NumKeptModes() const {
        return static_cast<int>(m_T.size());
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
    /// x_i = basis_i . v for every vector of the basis (one global reduction)
    void InnerProducts(const std::vector<mfem::Vector>& basis,
                       const mfem::Vector& v,
                       double* x) const;

    MPI_Comm m_comm;
    mfem::Solver* m_B = nullptr;
    /// The kept, orthonormal modes (k velocity-sized vectors)
    std::vector<mfem::Vector> m_T;
    /// A T of the current operator (k velocity-sized vectors)
    std::vector<mfem::Vector> m_AT;
    /// (T^T A T)^-1 (k x k, host)
    mfem::DenseMatrix m_E_inv;
    /// Work: the residual with its rigid part removed (one velocity-sized vector)
    mutable mfem::Vector m_r1;
};

} // namespace exaconstit::periodic
