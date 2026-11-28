#pragma once

#include "mfem.hpp"

#include <cmath>
#include <map>
#include <memory>

/**
 * @file hypre_matrix_utils.hpp
 * @brief Small helpers on hypre matrices shared by the periodic solvers
 *
 * Kernels on a hypre matrix's arrays run in hypre's execution space (`mfem::hypre_forall`): the
 * host for a CPU build of hypre, even in a GPU build of MFEM. Any MFEM vector such a kernel reads
 * must be read on that side too (`Read(mfem::HypreUsingGPU())`).
 */

namespace exaconstit::periodic {

/// Applies f(row, value&) to every stored entry of a hypre matrix (diag and offd parts)
template <typename RowFunc>
void ForEachRowEntry(mfem::HypreParMatrix& A, RowFunc f) {
    A.HypreReadWrite();
    hypre_ParCSRMatrix* h = A;
    for (hypre_CSRMatrix* block : {hypre_ParCSRMatrixDiag(h), hypre_ParCSRMatrixOffd(h)}) {
        if (hypre_CSRMatrixNumNonzeros(block) == 0) {
            continue;
        }
        const HYPRE_Int* row_start = hypre_CSRMatrixI(block);
        double* data = hypre_CSRMatrixData(block);
        mfem::hypre_forall(hypre_CSRMatrixNumRows(block), [=] MFEM_HOST_DEVICE(int i) {
            for (HYPRE_Int k = row_start[i]; k < row_start[i + 1]; k++) {
                f(i, data[k]);
            }
        });
    }
}

/**
 * @brief Square diagonal matrix diag(d) with the row (and column) partition of `row_part`
 *
 * @param comm     Communicator
 * @param d        The local diagonal entries (read on the host; setup only)
 * @param row_part This rank's first row and one past its last row (HypreParMatrix::RowPart())
 * @param global   Global size
 */
inline std::unique_ptr<mfem::HypreParMatrix> DiagonalMatrix(MPI_Comm comm,
                                                            const mfem::Vector& d,
                                                            const HYPRE_BigInt* row_part,
                                                            HYPRE_BigInt global) {
    const int n = d.Size();
    mfem::Array<int> I(n + 1);
    mfem::Array<HYPRE_BigInt> J(n);
    const double* d_h = d.HostRead();
    for (int i = 0; i < n; i++) {
        I[i] = i;
        J[i] = row_part[0] + i;
    }
    I[n] = n;
    HYPRE_BigInt part[2] = {row_part[0], row_part[1]};
    return std::make_unique<mfem::HypreParMatrix>(
        comm, n, global, global, I.GetData(), J.GetData(), d_h, part, part);
}

/**
 * @brief A copy of A without the entries of magnitude below `tolerance` (host side; setup only)
 *
 * `HypreParMatrix::Threshold()` is not used: it fails inside hypre when a rank's matrix has no
 * entry left.
 */
inline std::unique_ptr<mfem::HypreParMatrix> DropEntriesBelow(mfem::HypreParMatrix& A,
                                                              double tolerance) {
    A.HostRead();
    hypre_ParCSRMatrix* h = A;
    const hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(h);
    const hypre_CSRMatrix* offd = hypre_ParCSRMatrixOffd(h);
    const HYPRE_BigInt* col_map = hypre_ParCSRMatrixColMapOffd(h);
    const HYPRE_BigInt first_col = hypre_ParCSRMatrixFirstColDiag(h);
    const int num_rows = hypre_CSRMatrixNumRows(diag);
    mfem::Array<int> I(num_rows + 1);
    mfem::Array<HYPRE_BigInt> J;
    mfem::Array<double> values;
    I[0] = 0;
    for (int r = 0; r < num_rows; r++) {
        for (HYPRE_Int k = hypre_CSRMatrixI(diag)[r]; k < hypre_CSRMatrixI(diag)[r + 1]; k++) {
            const double v = hypre_CSRMatrixData(diag)[k];
            if (std::abs(v) >= tolerance) {
                J.Append(first_col + hypre_CSRMatrixJ(diag)[k]);
                values.Append(v);
            }
        }
        if (hypre_CSRMatrixNumNonzeros(offd) > 0) {
            for (HYPRE_Int k = hypre_CSRMatrixI(offd)[r]; k < hypre_CSRMatrixI(offd)[r + 1]; k++) {
                const double v = hypre_CSRMatrixData(offd)[k];
                if (std::abs(v) >= tolerance) {
                    J.Append(col_map[hypre_CSRMatrixJ(offd)[k]]);
                    values.Append(v);
                }
            }
        }
        I[r + 1] = J.Size();
    }
    HYPRE_BigInt row_part[2] = {A.RowPart()[0], A.RowPart()[1]};
    HYPRE_BigInt col_part[2] = {A.ColPart()[0], A.ColPart()[1]};
    return std::make_unique<mfem::HypreParMatrix>(A.GetComm(),
                                                  num_rows,
                                                  A.GetGlobalNumRows(),
                                                  A.GetGlobalNumCols(),
                                                  I.GetData(),
                                                  J.GetData(),
                                                  values.GetData(),
                                                  row_part,
                                                  col_part);
}

/**
 * @brief The entrywise (Hadamard) product A o B on the sparsity of A (host side; setup only)
 *
 * A and B have the same row and column partitions. Entries of A with no entry of B at the same
 * place give 0 (and are dropped).
 */
inline std::unique_ptr<mfem::HypreParMatrix> HadamardProduct(mfem::HypreParMatrix& A,
                                                             mfem::HypreParMatrix& B) {
    A.HostRead();
    B.HostRead();
    auto rows_of = [](mfem::HypreParMatrix& M, int r, std::map<HYPRE_BigInt, double>& row) {
        hypre_ParCSRMatrix* h = M;
        const hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(h);
        const hypre_CSRMatrix* offd = hypre_ParCSRMatrixOffd(h);
        const HYPRE_BigInt first_col = hypre_ParCSRMatrixFirstColDiag(h);
        const HYPRE_BigInt* col_map = hypre_ParCSRMatrixColMapOffd(h);
        row.clear();
        for (HYPRE_Int k = hypre_CSRMatrixI(diag)[r]; k < hypre_CSRMatrixI(diag)[r + 1]; k++) {
            row[first_col + hypre_CSRMatrixJ(diag)[k]] += hypre_CSRMatrixData(diag)[k];
        }
        if (hypre_CSRMatrixNumNonzeros(offd) > 0) {
            for (HYPRE_Int k = hypre_CSRMatrixI(offd)[r]; k < hypre_CSRMatrixI(offd)[r + 1]; k++) {
                row[col_map[hypre_CSRMatrixJ(offd)[k]]] += hypre_CSRMatrixData(offd)[k];
            }
        }
    };
    const int num_rows = A.Height();
    mfem::Array<int> I(num_rows + 1);
    mfem::Array<HYPRE_BigInt> J;
    mfem::Array<double> values;
    std::map<HYPRE_BigInt, double> row_a, row_b;
    I[0] = 0;
    for (int r = 0; r < num_rows; r++) {
        rows_of(A, r, row_a);
        rows_of(B, r, row_b);
        for (const auto& [col, a] : row_a) {
            const auto it = row_b.find(col);
            if (it != row_b.end() && a * it->second != 0.0) {
                J.Append(col);
                values.Append(a * it->second);
            }
        }
        I[r + 1] = J.Size();
    }
    HYPRE_BigInt row_part[2] = {A.RowPart()[0], A.RowPart()[1]};
    HYPRE_BigInt col_part[2] = {A.ColPart()[0], A.ColPart()[1]};
    return std::make_unique<mfem::HypreParMatrix>(A.GetComm(),
                                                  num_rows,
                                                  A.GetGlobalNumRows(),
                                                  A.GetGlobalNumCols(),
                                                  I.GetData(),
                                                  J.GetData(),
                                                  values.GetData(),
                                                  row_part,
                                                  col_part);
}

/**
 * @brief Local index of component (c + shift) mod 3 of the node of local true DOF i
 *
 * The three components of a node are true DOFs of the same rank: (n, c) is at 3 n + c (byVDIM)
 * or at n + c num_nodes (byNODES), with num_nodes = size / 3.
 */
MFEM_HOST_DEVICE inline int ShiftedComponentIndex(int i, int size, bool by_vdim, int shift) {
    if (by_vdim) {
        return 3 * (i / 3) + (i % 3 + shift) % 3;
    }
    const int num_nodes = size / 3;
    return i % num_nodes + num_nodes * ((i / num_nodes + shift) % 3);
}

/**
 * @brief Permutation P_s of a 3-component true-DOF space: (P_s)[(n,c), (n,c+s)] = 1
 *
 * So (P_s A P_s^T)[(n,c), (m,c)] = A[(n,c+s), (m,c+s)]. Local to each rank (setup only).
 */
inline std::unique_ptr<mfem::HypreParMatrix> ComponentShiftMatrix(
    MPI_Comm comm, const HYPRE_BigInt* row_part, HYPRE_BigInt global, bool by_vdim, int shift) {
    const int n = static_cast<int>(row_part[1] - row_part[0]);
    mfem::Array<int> I(n + 1);
    mfem::Array<HYPRE_BigInt> J(n);
    mfem::Vector ones(n);
    for (int i = 0; i < n; i++) {
        I[i] = i;
        J[i] = row_part[0] + ShiftedComponentIndex(i, n, by_vdim, shift);
        ones(i) = 1.0;
    }
    I[n] = n;
    HYPRE_BigInt part[2] = {row_part[0], row_part[1]};
    return std::make_unique<mfem::HypreParMatrix>(
        comm, n, global, global, I.GetData(), J.GetData(), ones.HostRead(), part, part);
}

} // namespace exaconstit::periodic
