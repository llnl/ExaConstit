#include "periodic_bcs/mortar_dual_basis.hpp"

#include <cmath>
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

std::vector<double> BiorthogonalCoefficients(const mfem::DenseMatrix& cross,
                                             const mfem::Vector& scale) {
    const int n = cross.Height();
    MFEM_VERIFY(cross.Width() == n && scale.Size() == n,
                "Dual basis: element matrix of unexpected size");
    mfem::DenseMatrixInverse inverse(cross);
    mfem::DenseMatrix cross_inv(n);
    inverse.GetInverseMatrix(cross_inv);
    MFEM_VERIFY(std::isfinite(cross_inv.MaxMaxNorm()),
                "Dual basis: singular element matrix (degenerate element?)");
    std::vector<double> A(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; i++) {
        MFEM_VERIFY(scale(i) > 0.0, "Dual basis: non-positive diagonal (inverted element?)");
        for (int j = 0; j < n; j++) {
            A[i * n + j] = scale(i) * cross_inv(i, j);
        }
    }
    return A;
}

DualCoefficients ElementDualBasisCoefficients(const mfem::DenseMatrix& mass,
                                              const mfem::Vector& lumped) {
    const int n = mass.Height();
    MFEM_VERIFY(n <= MAX_DUAL_NODES && mass.Width() == n && lumped.Size() == n,
                "Dual basis: element mass matrix of unexpected size");
    const std::vector<double> A = BiorthogonalCoefficients(mass, lumped);
    DualCoefficients result{};
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            result[i * MAX_DUAL_NODES + j] = A[i * n + j];
        }
    }
    return result;
}

std::vector<double> ModifiedCoefficients(int n,
                                         const std::vector<std::array<int, 2>>& edges,
                                         const std::vector<double>& A,
                                         const std::vector<bool>& dropped,
                                         const std::vector<bool>& unity) {
    std::vector<double> A_mod(static_cast<size_t>(n) * n, 0.0);

    // Kept rows start as the unmodified duals. Receivers: kept nodes of the partition of unity.
    int num_receivers_all = 0;
    for (int i = 0; i < n; i++) {
        if (!dropped[i]) {
            num_receivers_all += unity[i];
            for (int j = 0; j < n; j++) {
                A_mod[i * n + j] = A[i * n + j];
            }
        }
    }

    // Hand each dropped node's dual M_b of the partition of unity to its receivers: the kept unity
    // nodes sharing an element edge with b, or all kept unity nodes if there are none. Equal
    // weights, summing to 1 for every b. A dropped node outside the partition of unity (c_b = 0)
    // hands nothing on: constants do not need it.
    for (int b = 0; b < n; b++) {
        if (!dropped[b] || !unity[b]) {
            continue;
        }
        std::vector<bool> receives(n, false);
        int num_receivers = 0;
        for (const auto& e : edges) {
            const int other = (e[0] == b) ? e[1] : ((e[1] == b) ? e[0] : -1);
            if (other >= 0 && !dropped[other] && unity[other] && !receives[other]) {
                receives[other] = true;
                num_receivers++;
            }
        }
        if (num_receivers == 0) {
            for (int i = 0; i < n; i++) {
                receives[i] = !dropped[i] && unity[i];
            }
            num_receivers = num_receivers_all;
        }
        if (num_receivers == 0) {
            continue; // no kept unity node: the caller extends a neighbour's multiplier
        }
        const double w = 1.0 / num_receivers;
        for (int i = 0; i < n; i++) {
            if (receives[i]) {
                for (int j = 0; j < n; j++) {
                    A_mod[i * n + j] += w * A[b * n + j];
                }
            }
        }
    }
    return A_mod;
}

std::vector<std::array<int, 2>> LinearElementEdges(mfem::Geometry::Type geom) {
    return ElementEdges(geom);
}

DualCoefficients ModifiedDualBasisCoefficients(mfem::Geometry::Type geom,
                                               const DualCoefficients& A,
                                               const std::array<bool, MAX_DUAL_NODES>& dropped) {
    const int n = NumDualNodes(geom);
    std::vector<double> A_n(static_cast<size_t>(n) * n);
    std::vector<bool> dropped_n(n), unity(n, true);
    for (int i = 0; i < n; i++) {
        dropped_n[i] = dropped[i];
        for (int j = 0; j < n; j++) {
            A_n[i * n + j] = A[i * MAX_DUAL_NODES + j];
        }
    }
    const std::vector<double> A_mod = ModifiedCoefficients(
        n, ElementEdges(geom), A_n, dropped_n, unity);
    DualCoefficients result{};
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            result[i * MAX_DUAL_NODES + j] = A_mod[i * n + j];
        }
    }
    return result;
}

} // namespace exaconstit::periodic
