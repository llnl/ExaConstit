#include "periodic_bcs/rigid_mode_correction.hpp"

#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_log.hpp"

#include <cmath>

#include "periodic_bcs/periodic_constraints.hpp"

namespace exaconstit::periodic {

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
    double dots[MAX_MODES];
    for (auto& t : modes) {
        double norm2_before = mfem::InnerProduct(t, t);
        MPI_Allreduce(MPI_IN_PLACE, &norm2_before, 1, MPI_DOUBLE, MPI_SUM, m_comm);
        if (!(norm2_before > 0.0)) {
            continue;
        }
        for (int pass = 0; pass < 2; pass++) {
            InnerProducts(m_T, t, dots);
            for (size_t i = 0; i < m_T.size(); i++) {
                t.Add(-dots[i], m_T[i]);
            }
        }
        double norm2 = mfem::InnerProduct(t, t);
        MPI_Allreduce(MPI_IN_PLACE, &norm2, 1, MPI_DOUBLE, MPI_SUM, m_comm);
        if (!(norm2 > MODE_DROP_TOLERANCE * MODE_DROP_TOLERANCE * norm2_before)) {
            continue;
        }
        t *= 1.0 / std::sqrt(norm2);
        m_T.push_back(std::move(t));
    }
    m_AT.resize(m_T.size());
    m_r1.SetSize(height);
    m_r1.UseDevice(true);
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

void RigidModeCorrection::InnerProducts(const std::vector<mfem::Vector>& basis,
                                        const mfem::Vector& v,
                                        double* x) const {
    const int k = static_cast<int>(basis.size());
    for (int i = 0; i < k; i++) {
        x[i] = mfem::InnerProduct(basis[i], v);
    }
    MPI_Allreduce(MPI_IN_PLACE, x, k, MPI_DOUBLE, MPI_SUM, m_comm);
}

void RigidModeCorrection::SetOperator(const mfem::Operator& A) {
    CALI_CXX_MARK_SCOPE("periodic_rigid_mode_setup");
    MFEM_VERIFY(m_B != nullptr, "RigidModeCorrection: SetPreconditioner() first");
    MFEM_VERIFY(A.Height() == height, "RigidModeCorrection: size mismatch");
    m_B->SetOperator(A);
    const int k = NumKeptModes();
    for (int j = 0; j < k; j++) {
        m_AT[j].SetSize(height);
        m_AT[j].UseDevice(true);
        A.Mult(m_T[j], m_AT[j]);
    }
    // E = T^T A T (k x k), symmetric positive definite: T has independent columns, and A is
    // positive definite on the DOFs T uses (the pins remove the rigid motions, §12.3)
    mfem::DenseMatrix E(k);
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < k; i++) {
            E(i, j) = mfem::InnerProduct(m_T[i], m_AT[j]);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, E.GetData(), k * k, MPI_DOUBLE, MPI_SUM, m_comm);
    E.Symmetrize();
    for (int i = 0; i < k; i++) {
        MFEM_VERIFY(E(i, i) > 0.0,
                    "RigidModeCorrection: a coarse mode without energy (the operator is not "
                    "positive definite on the selected DOFs)");
    }
    m_E_inv.SetSize(k);
    if (k > 0) {
        mfem::DenseMatrixInverse(E).GetInverseMatrix(m_E_inv);
    }
}

void RigidModeCorrection::Mult(const mfem::Vector& r, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_rigid_mode_apply");
    const int k = NumKeptModes();
    // The four steps of (14.8a): (1) coef_r = E^-1 T^T r, the rigid part of the error of r;
    // (2) r1 = r - A T coef_r, the residual without it; (3) z = B r1; (4) y = z - T E^-1 (A T)^T z
    // + T coef_r, i.e. the rigid part of z replaced by the exact one
    double t_r[MAX_MODES], coef_r[MAX_MODES], at_z[MAX_MODES], coef_z[MAX_MODES];
    InnerProducts(m_T, r, t_r);
    m_E_inv.Mult(t_r, coef_r);
    m_r1 = r;
    for (int i = 0; i < k; i++) {
        m_r1.Add(-coef_r[i], m_AT[i]);
    }
    m_B->Mult(m_r1, y);
    InnerProducts(m_AT, y, at_z);
    m_E_inv.Mult(at_z, coef_z);
    for (int i = 0; i < k; i++) {
        y.Add(coef_r[i] - coef_z[i], m_T[i]);
    }
}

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

} // namespace exaconstit::periodic
