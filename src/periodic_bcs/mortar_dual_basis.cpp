#include "periodic_bcs/mortar_dual_basis.hpp"

#include <cmath>
#include <vector>

namespace exaconstit::periodic {

mfem::DenseMatrix BiorthogonalCoefficients(const mfem::DenseMatrix& cross,
                                           const mfem::Vector& scale) {
    const int n = cross.Height();
    MFEM_VERIFY(cross.Width() == n && scale.Size() == n,
                "Dual basis: element matrix of unexpected size");
    mfem::DenseMatrixInverse inverse(cross);
    mfem::DenseMatrix cross_inv(n);
    inverse.GetInverseMatrix(cross_inv);
    MFEM_VERIFY(std::isfinite(cross_inv.MaxMaxNorm()),
                "Dual basis: singular element matrix (degenerate element?)");
    mfem::DenseMatrix A(n);
    for (int i = 0; i < n; i++) {
        MFEM_VERIFY(scale(i) > 0.0, "Dual basis: non-positive diagonal (inverted element?)");
        for (int j = 0; j < n; j++) {
            A(i, j) = scale(i) * cross_inv(i, j);
        }
    }
    return A;
}

mfem::DenseMatrix ModifiedCoefficients(const std::vector<std::array<int, 2>>& edges,
                                       const mfem::DenseMatrix& A,
                                       const std::vector<bool>& dropped,
                                       const std::vector<bool>& unity) {
    const int n = A.Height();
    mfem::DenseMatrix A_mod(n);
    A_mod = 0.0;

    // Kept rows start as the unmodified duals. Receivers: kept nodes of the partition of unity.
    int num_receivers_all = 0;
    for (int i = 0; i < n; i++) {
        if (!dropped[i]) {
            num_receivers_all += unity[i];
            for (int j = 0; j < n; j++) {
                A_mod(i, j) = A(i, j);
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
                    A_mod(i, j) += w * A(b, j);
                }
            }
        }
    }
    return A_mod;
}

std::vector<std::array<int, 2>> LinearElementEdges(mfem::Geometry::Type geom) {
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

} // namespace exaconstit::periodic
