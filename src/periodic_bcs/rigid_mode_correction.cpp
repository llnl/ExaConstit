#include "periodic_bcs/rigid_mode_correction.hpp"

#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_log.hpp"

#include "mfem/general/reducers.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/periodic_constraints.hpp"

namespace exaconstit::periodic {

namespace {

using ModeValues = RigidModeCorrection::ModeValues;

/// Joins the partial dot products of two threads of a reduction (mfem::reduce)
struct ModeValuesSum {
    using value_type = ModeValues;
    static MFEM_HOST_DEVICE void Join(value_type& a, const value_type& b) {
        for (int j = 0; j < RigidModeCorrection::MAX_MODES; j++) {
            a.v[j] += b.v[j];
        }
    }
    static MFEM_HOST_DEVICE void SetInitialValue(value_type& a) {
        for (int j = 0; j < RigidModeCorrection::MAX_MODES; j++) {
            a.v[j] = 0.0;
        }
    }
};

/// x_j = (column j of the n x k block basis) . v on this rank: one reduction kernel, one sync
void LocalModeDots(const mfem::Vector& basis,
                   int k,
                   const mfem::Vector& v,
                   mfem::Array<ModeValues>& work,
                   double* x) {
    const int n = v.Size();
    ModeValues dots;
    ModeValuesSum::SetInitialValue(dots);
    if (k > 0 && n > 0) {
        const auto B = mfem::Reshape(basis.Read(), n, k);
        const auto V = v.Read();
        // Device reduction; without a device, mfem::reduce runs a host loop
        mfem::reduce(
            n,
            dots,
            [=] MFEM_HOST_DEVICE(int i, ModeValues& d) {
                for (int j = 0; j < k; j++) {
                    d.v[j] += B(i, j) * V[i];
                }
            },
            ModeValuesSum{},
            true,
            work);
    }
    for (int j = 0; j < k; j++) {
        x[j] = dots.v[j];
    }
}

/// y = x + basis c with the n x k block basis (y may be x): one kernel
void AddModes(
    const mfem::Vector& x, const mfem::Vector& basis, int k, const ModeValues& c, mfem::Vector& y) {
    const int n = x.Size();
    const auto B = mfem::Reshape(basis.Read(), n, k);
    const auto X = x.Read();
    auto Y = y.Write();
    const ModeValues coef = c;
    mfem::forall(n, [=] MFEM_HOST_DEVICE(int i) {
        double sum = X[i];
        for (int j = 0; j < k; j++) {
            sum += B(i, j) * coef.v[j];
        }
        Y[i] = sum;
    });
}

} // namespace

RigidModeCorrection::RigidModeCorrection(MPI_Comm comm, std::vector<mfem::Vector> modes)
    : mfem::Solver(modes.empty() ? 0 : modes[0].Size()), m_comm(comm) {
    MFEM_VERIFY(static_cast<int>(modes.size()) <= MAX_MODES,
                "RigidModeCorrection: at most " << MAX_MODES << " modes");
    // Orthonormalize the modes once (classical Gram-Schmidt, applied twice, against the kept ones:
    // three global reductions per mode). Orthonormal, independent columns make T^T A T symmetric
    // positive definite for an A that is positive definite on the selected DOFs, and its
    // conditioning independent of the length unit (rotations scale with the box size). A mode that
    // keeps less than MODE_DROP_TOLERANCE of its norm is zero (the selection removes it) or a
    // combination of the kept ones, and is dropped.
    const int n = height;
    m_T.UseDevice(true);
    m_T.SetSize(n * static_cast<int>(modes.size()));
    double dots[MAX_MODES];
    ModeValues minus_dots{};
    for (auto& t : modes) {
        double norm2_before = mfem::InnerProduct(t, t);
        MPI_Allreduce(MPI_IN_PLACE, &norm2_before, 1, MPI_DOUBLE, MPI_SUM, m_comm);
        if (!(norm2_before > 0.0)) {
            continue;
        }
        for (int pass = 0; pass < 2; pass++) {
            InnerProducts(m_T, t, dots);
            for (int i = 0; i < m_k; i++) {
                minus_dots.v[i] = -dots[i];
            }
            AddModes(t, m_T, m_k, minus_dots, t);
        }
        double norm2 = mfem::InnerProduct(t, t);
        MPI_Allreduce(MPI_IN_PLACE, &norm2, 1, MPI_DOUBLE, MPI_SUM, m_comm);
        if (!(norm2 > MODE_DROP_TOLERANCE * MODE_DROP_TOLERANCE * norm2_before)) {
            continue;
        }
        t *= 1.0 / std::sqrt(norm2);
        CopyIntoBlock(m_T, m_k * n, t);
        m_k++;
    }
    // Keep the first k columns (the block is column-major, so they are its first n k entries)
    m_T.SetSize(n * m_k);
    m_AT.UseDevice(true);
#ifdef EXACONSTIT_RIGID_MODE_ONE_REDUCTION
    m_BAT.UseDevice(true);
#else
    m_r1.SetSize(height);
    m_r1.UseDevice(true);
#endif
}

std::unique_ptr<RigidModeCorrection>
RigidModeCorrection::ForConstraints(const PeriodicConstraints& constraints,
                                    const mfem::Vector& select) {
    const mfem::ParGridFunction& ref_coords = constraints.GetReferenceCoordinates();
    MPI_Comm comm = ref_coords.ParFESpace()->GetComm();
    mfem::Vector coords;
    ref_coords.GetTrueDofs(coords);
    return std::make_unique<RigidModeCorrection>(
        comm, RigidBodyModes(coords, select, constraints.VelocityByVDim(), comm));
}

void RigidModeCorrection::InnerProducts(const mfem::Vector& basis,
                                        const mfem::Vector& v,
                                        double* x) const {
    LocalModeDots(basis, m_k, v, m_dot_work, x);
    MPI_Allreduce(MPI_IN_PLACE, x, m_k, MPI_DOUBLE, MPI_SUM, m_comm);
}

void RigidModeCorrection::SetOperator(const mfem::Operator& A) {
    CALI_CXX_MARK_SCOPE("periodic_rigid_mode_setup");
    MFEM_VERIFY(m_B != nullptr, "RigidModeCorrection: SetPreconditioner() first");
    MFEM_VERIFY(A.Height() == height, "RigidModeCorrection: size mismatch");
    m_B->SetOperator(A);
    const int k = m_k;
    const int n = height;
    // A T column by column, and E = T^T A T (k x k) column j = T^T (A T)_j. E is symmetric
    // positive definite: T has independent columns, and A is positive definite on the DOFs T uses
    // (the pins remove the rigid motions, §12.3). The columns are copied, not viewed (see
    // block_vector_utils.hpp); this is setup only.
    m_AT.SetSize(n * k);
    mfem::Vector t(n), at(n);
    t.UseDevice(true);
    at.UseDevice(true);
    // E in the first k^2 entries (column-major, as DenseMatrix); the one-reduction build puts G
    // in the next k^2 and reduces both together
    double EG[2 * MAX_MODES * MAX_MODES];
    int num_reduced = k * k;
    for (int j = 0; j < k; j++) {
        CopyFromBlock(m_T, j * n, t);
        A.Mult(t, at);
        CopyIntoBlock(m_AT, j * n, at);
        LocalModeDots(m_T, k, at, m_dot_work, &EG[j * k]);
    }
#ifdef EXACONSTIT_RIGID_MODE_ONE_REDUCTION
    SetupOneReduction(EG + k * k);
    num_reduced = 2 * k * k;
#endif
    MPI_Allreduce(MPI_IN_PLACE, EG, num_reduced, MPI_DOUBLE, MPI_SUM, m_comm);
    mfem::DenseMatrix E(EG, k, k);
    E.Symmetrize();
    // A diagonal entry <= 0 (or NaN): A is not positive definite on the modes, e.g. the tangent
    // of a diverging Newton iterate. The same on every rank (E is reduced), so every rank throws,
    // and SystemDriver::Solve() counts the attempt as failed and retries the step with a smaller
    // dt, as for a failed material update.
    for (int i = 0; i < k; i++) {
        if (!(E(i, i) > 0.0)) {
            std::ostringstream msg;
            msg << "RigidModeCorrection: coarse mode " << i
                << " has energy (T^T A T)_ii = " << E(i, i)
                << " <= 0: the operator is not positive definite on the selected DOFs (e.g. the "
                   "tangent of a diverging Newton iterate); this solve fails";
            throw std::runtime_error(msg.str());
        }
    }
    m_E_inv.SetSize(k);
    if (k > 0) {
        mfem::DenseMatrixInverse(E).GetInverseMatrix(m_E_inv);
    }
#ifdef EXACONSTIT_RIGID_MODE_ONE_REDUCTION
    m_G.SetSize(k);
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < k; i++) {
            m_G(i, j) = EG[(k + j) * k + i];
        }
    }
#endif
}

#ifndef EXACONSTIT_RIGID_MODE_ONE_REDUCTION

void RigidModeCorrection::Mult(const mfem::Vector& r, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_rigid_mode_apply");
    const int k = m_k;
    // The four steps of (14.8a): (1) coef_r = E^-1 T^T r, the rigid part of the error of r;
    // (2) r1 = r - A T coef_r, the residual without it; (3) z = B r1; (4) y = z - T E^-1 (A T)^T z
    // + T coef_r, i.e. the rigid part of z replaced by the exact one
    double t_r[MAX_MODES], at_z[MAX_MODES];
    ModeValues coef_r{}, coef_z{}, update{};
    InnerProducts(m_T, r, t_r);
    m_E_inv.Mult(t_r, coef_r.v);
    for (int i = 0; i < k; i++) {
        update.v[i] = -coef_r.v[i];
    }
    AddModes(r, m_AT, k, update, m_r1);
    {
        CALI_CXX_MARK_SCOPE("periodic_rigid_mode_preconditioner");
        m_B->Mult(m_r1, y);
    }
    InnerProducts(m_AT, y, at_z);
    m_E_inv.Mult(at_z, coef_z.v);
    for (int i = 0; i < k; i++) {
        update.v[i] = coef_r.v[i] - coef_z.v[i];
    }
    AddModes(y, m_T, k, update, y);
}

#else // EXACONSTIT_RIGID_MODE_ONE_REDUCTION: the one-reduction form (theory manual (14.8b))

void RigidModeCorrection::SetupOneReduction(double* G) {
    // B A T column by column, and the local part of G = (A T)^T B (A T) (column j =
    // (A T)^T (B A T)_j), reduced by SetOperator() with E. With hypre's AMG as B, its setup runs
    // here, at its first application.
    const int k = m_k;
    const int n = height;
    m_BAT.SetSize(n * k);
    mfem::Vector at(n), bat(n);
    at.UseDevice(true);
    bat.UseDevice(true);
    for (int j = 0; j < k; j++) {
        CopyFromBlock(m_AT, j * n, at);
        m_B->Mult(at, bat);
        CopyIntoBlock(m_BAT, j * n, bat);
        LocalModeDots(m_AT, k, bat, m_dot_work, &G[j * k]);
    }
}

void RigidModeCorrection::Mult(const mfem::Vector& r, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_rigid_mode_apply");
    const int k = m_k;
    // (14.8b): z0 = B r; c = E^-1 T^T r, the rigid part of the error of r;
    // d = E^-1 ((A T)^T z0 - G c), the rigid part of B (r - A T c) in the energy norm;
    // y = z0 - (B A T) c + T (c - d) = P r + (I - P A) B (I - A P) r for a linear B
    {
        CALI_CXX_MARK_SCOPE("periodic_rigid_mode_preconditioner");
        m_B->Mult(r, y);
    }
    if (k == 0) {
        return; // k is the same on every rank
    }
    // [T^T r; (A T)^T z0]: both local dot products first, then ONE global reduction of 2 k values
    double dots[2 * MAX_MODES];
    LocalModeDots(m_T, k, r, m_dot_work, dots);
    LocalModeDots(m_AT, k, y, m_dot_work, dots + k);
    MPI_Allreduce(MPI_IN_PLACE, dots, 2 * k, MPI_DOUBLE, MPI_SUM, m_comm);
    ModeValues c{}, minus_c{}, c_minus_d{};
    double Gc[MAX_MODES], d[MAX_MODES];
    m_E_inv.Mult(dots, c.v);
    m_G.Mult(c.v, Gc);
    for (int i = 0; i < k; i++) {
        dots[k + i] -= Gc[i];
    }
    m_E_inv.Mult(dots + k, d);
    for (int i = 0; i < k; i++) {
        minus_c.v[i] = -c.v[i];
        c_minus_d.v[i] = c.v[i] - d[i];
    }
    AddModes(y, m_BAT, k, minus_c, y);
    AddModes(y, m_T, k, c_minus_d, y);
}

#endif // EXACONSTIT_RIGID_MODE_ONE_REDUCTION

std::vector<mfem::Vector> RigidModeCorrection::RigidBodyModes(const mfem::Vector& coords,
                                                              const mfem::Vector& select,
                                                              bool by_vdim,
                                                              MPI_Comm comm) {
    const int n = coords.Size();
    MFEM_VERIFY(n % 3 == 0 && select.Size() == n, "RigidBodyModes: 3D vector true-DOF vectors");
    const int num_nodes = n / 3;
    using exaconstit::kernel::ColumnMajorView;
    // (node, component) views of the true-DOF vectors in either ordering, as in
    // MechOperatorJacobiSmoother: byNODES is (num_nodes, 3), byVDIM (3, num_nodes)
    // Rotation axes through the centroid of the nodes (any point would do; the centroid keeps the
    // translation and rotation vectors close to orthogonal)
    double centroid[4] = {0.0, 0.0, 0.0, static_cast<double>(num_nodes)};
    {
        const auto X_nodes = ColumnMajorView(coords.HostRead(), num_nodes, 3);
        const auto X_vdim = ColumnMajorView(coords.HostRead(), 3, num_nodes);
        for (int v = 0; v < num_nodes; v++) {
            for (int c = 0; c < 3; c++) {
                centroid[c] += by_vdim ? X_vdim(c, v) : X_nodes(v, c);
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, centroid, 4, MPI_DOUBLE, MPI_SUM, comm);
    const double x0 = centroid[0] / centroid[3], y0 = centroid[1] / centroid[3],
                 z0 = centroid[2] / centroid[3];

    std::vector<mfem::Vector> modes(6);
    for (auto& t : modes) {
        t.SetSize(n);
        t.UseDevice(true);
    }
    // Mode m at (node, component c): translations e_c; rotation about axis a: (e_a x (X - X0))_c
    const auto X_nodes = ColumnMajorView(coords.Read(), num_nodes, 3);
    const auto X_vdim = ColumnMajorView(coords.Read(), 3, num_nodes);
    const auto S_nodes = ColumnMajorView(select.Read(), num_nodes, 3);
    const auto S_vdim = ColumnMajorView(select.Read(), 3, num_nodes);
    for (int m = 0; m < 6; m++) {
        double* t_data = modes[m].Write();
        auto T_nodes = ColumnMajorView(t_data, num_nodes, 3);
        auto T_vdim = ColumnMajorView(t_data, 3, num_nodes);
        mfem::forall(num_nodes, [=] MFEM_HOST_DEVICE(int node) {
            double p[3];
            for (int c = 0; c < 3; c++) {
                p[c] = by_vdim ? X_vdim(c, node) : X_nodes(node, c);
            }
            p[0] -= x0;
            p[1] -= y0;
            p[2] -= z0;
            for (int c = 0; c < 3; c++) {
                double value;
                if (m < 3) {
                    value = (c == m) ? 1.0 : 0.0;
                } else {
                    // e_a x p: -p[a + 2] in component a + 1, p[a + 1] in component a + 2, 0 in
                    // component a (indices mod 3)
                    const int a = m - 3;
                    value = (c == (a + 1) % 3)   ? -p[(a + 2) % 3]
                            : (c == (a + 2) % 3) ? p[(a + 1) % 3]
                                                 : 0.0;
                }
                const double s = by_vdim ? S_vdim(c, node) : S_nodes(node, c);
                double& t = by_vdim ? T_vdim(c, node) : T_nodes(node, c);
                t = s * value;
            }
        });
    }
    return modes;
}

std::size_t RigidModeCorrection::MemoryBytes() const {
    return VectorBytes(m_T) + VectorBytes(m_AT) + VectorBytes(m_r1) + VectorBytes(m_BAT) +
           m_dot_work.MemoryUsage() +
           static_cast<std::size_t>(m_E_inv.Height() * m_E_inv.Width() +
                                    m_G.Height() * m_G.Width()) *
               sizeof(double);
}

} // namespace exaconstit::periodic
