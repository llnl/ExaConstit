#pragma once

#include "mfem.hpp"

#include <cstddef>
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
 * two vector updates with the k stored columns of T or A T, and two global reductions of k values
 * (k <= 6); no extra product with A. T and A T are each one contiguous n x k block (column j is
 * mode j), so the k dot products of a projection are one reduction kernel with one device sync,
 * and each update is one kernel.
 *
 * One-reduction form (opt-in build option EXACONSTIT_RIGID_MODE_ONE_REDUCTION, default OFF). For
 * a linear B that does not change between two SetOperator() calls (all preconditioners the
 * periodic solvers wrap), B (r - A T c) = B r - (B A T) c, so with c = E^-1 T^T r, E = T^T A T
 * and G = (A T)^T B (A T)
 * \f[
 *     M r = z_0 - (B A T)\, c + T\, (c - d), \qquad z_0 = B r, \qquad
 *     d = E^{-1} \big( (A T)^T z_0 - G\, c \big)
 * \f]
 * (theory manual (14.8b)), the same M up to round-off. T^T r and (A T)^T z_0 are then reduced
 * together: ONE global reduction of 2 k values per application instead of two of k. SetOperator()
 * also stores B A T (k more applications of B per operator; with AMG its setup moves there) and G,
 * reduced with E; the work vector is replaced by the k columns of B A T. Worth it only where the
 * latency of a global reduction outweighs k extra applications of B per operator (many ranks,
 * many Krylov iterations per Newton step, a cheap B); see doc/periodic_bcs.md.
 */

namespace exaconstit::periodic {

class PeriodicConstraints;

/**
 * @brief The balanced coarse correction M = P + (I - P A) B (I - A P) with the rigid body modes
 *        (see the file documentation)
 */
class RigidModeCorrection : public mfem::Solver {
public:
    /// Largest number of coarse modes (the rigid body modes of a 3D body)
    static constexpr int MAX_MODES = 6;
    /// One value per coarse mode (k dot products or k coefficients; entries k and above unused).
    /// Public only because the device reduction in the .cpp (an nvcc extended lambda) names it;
    /// not part of the interface.
    struct ModeValues {
        double v[MAX_MODES];
    };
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
    static std::unique_ptr<RigidModeCorrection>
    ForConstraints(const PeriodicConstraints& constraints, const mfem::Vector& select);

    /// The preconditioner B (not owned); call before SetOperator(). B always starts from zero.
    /// With the one-reduction build it must be linear and must not change until the next
    /// SetOperator() (see the file documentation).
    void SetPreconditioner(mfem::Solver& B) {
        m_B = &B;
        B.iterative_mode = false;
    }

    /**
     * @brief Passes A on to B, then computes A T and the coarse matrix T^T A T (collective; the
     *        one-reduction build also B A T and (A T)^T B (A T))
     *
     * @throws std::runtime_error if T^T A T has a diagonal entry that is not positive (A is not
     *         positive definite on the modes, e.g. the tangent of a diverging Newton iterate; the
     *         same on every rank). SystemDriver::Solve() then retries the step with a smaller dt.
     */
    void SetOperator(const mfem::Operator& A) override;

    /// y = M r (collective: two global reductions of NumKeptModes() values, one of
    /// 2 NumKeptModes() values with the one-reduction build); y must not be r
    void Mult(const mfem::Vector& r, mfem::Vector& y) const override;

    /// Bytes held on this rank: T, A T and the work vector, 2 k + 1 velocity-sized vectors (T, A T
    /// and B A T, 3 k, with the one-reduction build) (memory diagnostics)
    std::size_t MemoryBytes() const;

    /// Number of coarse modes kept at construction (0 to MAX_MODES)
    int NumKeptModes() const {
        return m_k;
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
    /// x_j = (column j of basis) . v for the first NumKeptModes() columns of an n x k block (one
    /// reduction kernel and one global reduction)
    void InnerProducts(const mfem::Vector& basis, const mfem::Vector& v, double* x) const;

    /// One-reduction build only: computes B A T and this rank's part of G = (A T)^T B (A T) into
    /// G (k x k, column-major), reduced by SetOperator() together with E
    void SetupOneReduction(double* G);

    /// Communicator of the operator's rows (the reductions of the k dot products)
    MPI_Comm m_comm;
    /// The preconditioner B (not owned; SetPreconditioner())
    mfem::Solver* m_B = nullptr;
    /// Number of kept modes k
    int m_k = 0;
    /// The kept, orthonormal modes: an n x k block, column j is mode j (mfem::Reshape(…, n, k))
    mfem::Vector m_T;
    /// A T of the current operator (n x k block, as m_T)
    mfem::Vector m_AT;
    /// (T^T A T)^-1 (k x k, host)
    mfem::DenseMatrix m_E_inv;
    /// Work: the residual with its rigid part removed (one velocity-sized vector; empty with the
    /// one-reduction build)
    mutable mfem::Vector m_r1;
    /// One-reduction build only (empty otherwise): B A T of the current operator and
    /// preconditioner (n x k block, as m_T) and G = (A T)^T B (A T) (k x k, host; not
    /// symmetrized, B need not be symmetric). Declared in every build so the class layout does not
    /// depend on the option.
    mfem::Vector m_BAT;
    mfem::DenseMatrix m_G;
    /// Work: the per-block partial dot products of a device reduction (mfem::reduce)
    mutable mfem::Array<ModeValues> m_dot_work;
};

} // namespace exaconstit::periodic
