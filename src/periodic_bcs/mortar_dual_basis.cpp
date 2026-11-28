#include "periodic_bcs/mortar_dual_basis.hpp"

#include <vector>

namespace exaconstit::periodic {

namespace {

/// Element edges (pairs of local vertices) of each linear boundary element, in MFEM vertex order
std::vector<std::array<int, 2>> ElementEdges(mfem::Geometry::Type geom) {
    switch (geom) {
    case mfem::Geometry::SEGMENT:
        return {{0, 1}};
    case mfem::Geometry::TRIANGLE:
        return {{0, 1}, {1, 2}, {2, 0}};
    case mfem::Geometry::SQUARE:
        return {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
    default:
        MFEM_ABORT("Mortar dual basis: unsupported boundary geometry " << geom);
    }
    return {};
}

} // namespace

int NumDualNodes(mfem::Geometry::Type geom) {
    switch (geom) {
    case mfem::Geometry::SEGMENT:
        return 2;
    case mfem::Geometry::TRIANGLE:
        return 3;
    case mfem::Geometry::SQUARE:
        return 4;
    default:
        MFEM_ABORT("Mortar dual basis: unsupported boundary geometry " << geom);
    }
    return 0;
}

DualCoefficients DualBasisCoefficients(mfem::Geometry::Type geom) {
    DualCoefficients A{};
    const int n = NumDualNodes(geom);
    if (geom == mfem::Geometry::SQUARE) {
        // Segment duals m_0 = 2 n_0 - n_1, m_1 = 2 n_1 - n_0, as a 2x2 matrix a[p][p'].
        const double a[2][2] = {{2.0, -1.0}, {-1.0, 2.0}};
        // (p, q) = (x side, y side) of each MFEM square vertex (0,0), (1,0), (1,1), (0,1)
        const int p_of[4] = {0, 1, 1, 0};
        const int q_of[4] = {0, 0, 1, 1};
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                A[i * MAX_DUAL_NODES + j] = a[p_of[i]][p_of[j]] * a[q_of[i]][q_of[j]];
            }
        }
    } else {
        // Simplex of dimension d = n - 1: A = (d + 2) I - 1 1^T (theory manual (7.6))
        const double d_plus_2 = static_cast<double>(n + 1);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                A[i * MAX_DUAL_NODES + j] = (i == j ? d_plus_2 : 0.0) - 1.0;
            }
        }
    }
    return A;
}

DualCoefficients ElementDualBasisCoefficients(const mfem::DenseMatrix& mass,
                                              const mfem::Vector& lumped) {
    const int n = mass.Height();
    MFEM_VERIFY(n <= MAX_DUAL_NODES && mass.Width() == n && lumped.Size() == n,
                "Dual basis: element mass matrix of unexpected size");
    mfem::DenseMatrixInverse inverse(mass);
    mfem::DenseMatrix mass_inv(n);
    inverse.GetInverseMatrix(mass_inv);
    DualCoefficients A{};
    for (int i = 0; i < n; i++) {
        MFEM_VERIFY(lumped(i) > 0.0, "Dual basis: non-positive lumped mass (inverted element?)");
        for (int j = 0; j < n; j++) {
            A[i * MAX_DUAL_NODES + j] = lumped(i) * mass_inv(i, j);
        }
    }
    return A;
}

DualCoefficients ModifiedDualBasisCoefficients(mfem::Geometry::Type geom,
                                               const DualCoefficients& A,
                                               const std::array<bool, MAX_DUAL_NODES>& dropped) {
    const int n = NumDualNodes(geom);
    DualCoefficients A_mod{};

    int num_kept = 0;
    for (int i = 0; i < n; i++) {
        num_kept += !dropped[i];
    }
    if (num_kept == 0) {
        return A_mod; // no multiplier on this element
    }

    // Kept rows start as the unmodified duals.
    for (int i = 0; i < n; i++) {
        if (!dropped[i]) {
            for (int j = 0; j < n; j++) {
                A_mod[i * MAX_DUAL_NODES + j] = A[i * MAX_DUAL_NODES + j];
            }
        }
    }

    // Hand each dropped node's dual M_b to its receivers: the kept nodes sharing an element edge
    // with b, or all kept nodes if there are none. Equal weights, summing to 1 for every b.
    const auto edges = ElementEdges(geom);
    for (int b = 0; b < n; b++) {
        if (!dropped[b]) {
            continue;
        }
        std::array<bool, MAX_DUAL_NODES> receives = {false, false, false, false};
        int num_receivers = 0;
        for (const auto& e : edges) {
            const int other = (e[0] == b) ? e[1] : ((e[1] == b) ? e[0] : -1);
            if (other >= 0 && !dropped[other] && !receives[other]) {
                receives[other] = true;
                num_receivers++;
            }
        }
        if (num_receivers == 0) {
            for (int i = 0; i < n; i++) {
                receives[i] = !dropped[i];
            }
            num_receivers = num_kept;
        }
        const double w = 1.0 / num_receivers;
        for (int i = 0; i < n; i++) {
            if (receives[i]) {
                for (int j = 0; j < n; j++) {
                    A_mod[i * MAX_DUAL_NODES + j] += w * A[b * MAX_DUAL_NODES + j];
                }
            }
        }
    }
    return A_mod;
}

} // namespace exaconstit::periodic
