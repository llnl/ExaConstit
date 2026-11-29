#include "periodic_bcs/rigid_mode_correction.hpp"

#include "utilities/mechanics_log.hpp"

#include <cmath>

namespace exaconstit::periodic {

namespace {

/**
 * @brief Eigen decomposition of a small symmetric matrix by cyclic Jacobi rotations (host)
 *
 * MFEM's DenseMatrixEigensystem needs LAPACK, which the ExaConstit stacks do not always have. On
 * return W holds the eigenvalues on its diagonal and V the eigenvectors as columns.
 */
void SymmetricEigen(mfem::DenseMatrix& W, mfem::DenseMatrix& V) {
    const int k = W.Height();
    V.SetSize(k);
    V = 0.0;
    for (int i = 0; i < k; i++) {
        V(i, i) = 1.0;
    }
    constexpr int MAX_SWEEPS = 100;
    for (int sweep = 0; sweep < MAX_SWEEPS; sweep++) {
        double off = 0.0;
        for (int p = 0; p < k; p++) {
            for (int q = p + 1; q < k; q++) {
                off += W(p, q) * W(p, q);
            }
        }
        if (off <= 1e-32 * W.FNorm2()) {
            return;
        }
        for (int p = 0; p < k; p++) {
            for (int q = p + 1; q < k; q++) {
                if (W(p, q) == 0.0) {
                    continue;
                }
                // Rotation that zeroes W(p, q) (Golub and Van Loan, Algorithm 8.4.2)
                const double theta = 0.5 * (W(q, q) - W(p, p)) / W(p, q);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                                 (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int r = 0; r < k; r++) {
                    const double wp = W(r, p), wq = W(r, q);
                    W(r, p) = c * wp - s * wq;
                    W(r, q) = s * wp + c * wq;
                }
                for (int r = 0; r < k; r++) {
                    const double wp = W(p, r), wq = W(q, r);
                    W(p, r) = c * wp - s * wq;
                    W(q, r) = s * wp + c * wq;
                }
                for (int r = 0; r < k; r++) {
                    const double vp = V(r, p), vq = V(r, q);
                    V(r, p) = c * vp - s * vq;
                    V(r, q) = s * vp + c * vq;
                }
            }
        }
    }
}

} // namespace

RigidModeCorrection::RigidModeCorrection(MPI_Comm comm, std::vector<mfem::Vector> modes)
    : mfem::Solver(modes.empty() ? 0 : modes[0].Size()), m_comm(comm), m_T(std::move(modes)) {
    // Unit length, so that the coarse matrix and its drop tolerance do not depend on the length
    // unit (rotations scale with the box size)
    const int k = static_cast<int>(m_T.size());
    std::vector<double> norm2(k);
    for (int i = 0; i < k; i++) {
        norm2[i] = mfem::InnerProduct(m_T[i], m_T[i]);
    }
    MPI_Allreduce(MPI_IN_PLACE, norm2.data(), k, MPI_DOUBLE, MPI_SUM, m_comm);
    for (int i = 0; i < k; i++) {
        if (norm2[i] > 0.0) {
            m_T[i] *= 1.0 / std::sqrt(norm2[i]);
        }
    }
    m_AT.resize(k);
    m_r1.SetSize(height);
    m_r1.UseDevice(true);
}

void RigidModeCorrection::Project(const std::vector<mfem::Vector>& basis,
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
    const int k = static_cast<int>(m_T.size());
    for (int j = 0; j < k; j++) {
        m_AT[j].SetSize(height);
        m_AT[j].UseDevice(true);
        A.Mult(m_T[j], m_AT[j]);
    }
    mfem::DenseMatrix E(k);
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < k; i++) {
            E(i, j) = mfem::InnerProduct(m_T[i], m_AT[j]);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, E.GetData(), k * k, MPI_DOUBLE, MPI_SUM, m_comm);
    E.Symmetrize();

    // Pseudo-inverse: directions of span T without energy (a mode the selection removes entirely)
    // are dropped
    mfem::DenseMatrix V;
    SymmetricEigen(E, V);
    double lambda_max = 0.0;
    for (int m = 0; m < k; m++) {
        lambda_max = std::max(lambda_max, E(m, m));
    }
    m_E_pinv.SetSize(k);
    m_E_pinv = 0.0;
    m_kept = 0;
    for (int m = 0; m < k; m++) {
        const double lambda = E(m, m);
        if (!(lambda > COARSE_DROP_TOLERANCE * lambda_max)) {
            continue;
        }
        m_kept++;
        for (int j = 0; j < k; j++) {
            for (int i = 0; i < k; i++) {
                m_E_pinv(i, j) += V(i, m) * V(j, m) / lambda;
            }
        }
    }
}

void RigidModeCorrection::Mult(const mfem::Vector& r, mfem::Vector& y) const {
    const int k = static_cast<int>(m_T.size());
    double a[6], c[6], b[6], d[6];
    MFEM_VERIFY(k <= 6, "RigidModeCorrection: at most 6 modes");
    // c = E^+ T^T r; r1 = (I - A P) r = r - (A T) c
    Project(m_T, r, a);
    for (int i = 0; i < k; i++) {
        c[i] = 0.0;
        for (int j = 0; j < k; j++) {
            c[i] += m_E_pinv(i, j) * a[j];
        }
    }
    m_r1 = r;
    for (int i = 0; i < k; i++) {
        m_r1.Add(-c[i], m_AT[i]);
    }
    // z = B r1; y = (I - P A) z + P r = z - T (E^+ (A T)^T z) + T c
    m_B->Mult(m_r1, y);
    Project(m_AT, y, b);
    for (int i = 0; i < k; i++) {
        d[i] = 0.0;
        for (int j = 0; j < k; j++) {
            d[i] += m_E_pinv(i, j) * b[j];
        }
    }
    for (int i = 0; i < k; i++) {
        y.Add(c[i] - d[i], m_T[i]);
    }
}

std::vector<mfem::Vector> RigidModeCorrection::RigidBodyModes(const mfem::Vector& coords,
                                                              const mfem::Vector& select,
                                                              bool by_vdim,
                                                              MPI_Comm comm) {
    const int n = coords.Size();
    MFEM_VERIFY(n % 3 == 0 && select.Size() == n, "RigidBodyModes: 3D vector true-DOF vectors");
    const int num_nodes = n / 3;
    // Rotation axes through the centroid of the nodes (any point would do; the centroid keeps the
    // translation and rotation vectors close to orthogonal)
    double centroid[4] = {0.0, 0.0, 0.0, static_cast<double>(num_nodes)};
    {
        const auto X = coords.HostRead();
        for (int v = 0; v < num_nodes; v++) {
            for (int c = 0; c < 3; c++) {
                centroid[c] += X[by_vdim ? 3 * v + c : c * num_nodes + v];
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
    const auto X = coords.Read();
    const auto S = select.Read();
    for (int m = 0; m < 6; m++) {
        auto T = modes[m].Write();
        mfem::forall(n, [=] MFEM_HOST_DEVICE(int i) {
            const int c = by_vdim ? i % 3 : i / num_nodes;
            const int node = by_vdim ? i / 3 : i % num_nodes;
            const double p[3] = {X[by_vdim ? 3 * node : node] - x0,
                                 X[by_vdim ? 3 * node + 1 : num_nodes + node] - y0,
                                 X[by_vdim ? 3 * node + 2 : 2 * num_nodes + node] - z0};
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
            T[i] = S[i] * value;
        });
    }
    return modes;
}

} // namespace exaconstit::periodic
