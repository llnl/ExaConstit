#pragma once

#include "mfem.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>

/**
 * @file hypre_matrix_utils.hpp
 * @brief Small helpers on hypre matrices shared by the periodic solvers
 *
 * Kernels on a hypre matrix's arrays run in hypre's execution space (`mfem::hypre_forall`): the
 * host for a CPU build of hypre, even in a GPU build of MFEM. Any MFEM vector such a kernel reads
 * must be read on that side too (`Read(mfem::HypreUsingGPU())`).
 *
 * The host-side helpers read their input matrices on the host (`HostRead()`), which also tells
 * hypre the matrix lives there. The ExaConstit MFEM fork moves a matrix back to hypre's memory
 * space before these uses, so the helpers leave their inputs where they are:
 * `HypreParMatrix::Mult()` and `MultTranspose()`, `GetDiag(Vector&)`, `Transpose()`, `FNorm()`,
 * `EliminateRowsCols(rows_cols)`, `EliminateCols()` and `EliminateRows()`; the functions
 * `ParMult()`, `RAP()`, `Add()` and `ParAdd()`; `HypreSolver::Setup()` / `Mult()` (BoomerAMG and
 * the other hypre solvers) and `HypreSmoother::SetOperator()` / `Mult()`. Anything else, raw
 * hypre calls on the `hypre_ParCSRMatrix` included, needs `HypreRead()` after a host access.
 */

namespace exaconstit::periodic {

/**
 * @brief Full assembly from the local gradient (ExaParNonlinearForm with deferred parallel
 *        assembly): K_e arrives matrix-free, and the periodic solvers assemble only the matrix
 *        they need, T^T A_l T, instead of holding K = P^T A_l P as well
 */
struct DeferredGradient {
    /// T -> T^T A_l T for the current local gradient A_l (ExaParNonlinearForm::AssembleRAP)
    std::function<std::unique_ptr<mfem::HypreParMatrix>(const mfem::HypreParMatrix&)> assemble_rap;
    /// The prolongation P (L-DOFs x true DOFs)
    mfem::HypreParMatrix* prolongation = nullptr;
};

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
 * @brief A copy of A without the entries below `relative_tolerance` times the largest magnitude in
 *        their row (host side; setup only)
 *
 * Unit-free when every entry of a row has the same units, as in the periodic constraint.
 */
inline std::unique_ptr<mfem::HypreParMatrix> DropEntriesRelativeToRow(mfem::HypreParMatrix& A,
                                                                      double relative_tolerance) {
    A.HostRead();
    hypre_ParCSRMatrix* h = A;
    const hypre_CSRMatrix* blocks[2] = {hypre_ParCSRMatrixDiag(h), hypre_ParCSRMatrixOffd(h)};
    const HYPRE_BigInt* col_map = hypre_ParCSRMatrixColMapOffd(h);
    const HYPRE_BigInt first_col = hypre_ParCSRMatrixFirstColDiag(h);
    const int num_rows = hypre_CSRMatrixNumRows(blocks[0]);
    mfem::Array<int> I(num_rows + 1);
    mfem::Array<HYPRE_BigInt> J;
    mfem::Array<double> values;
    I[0] = 0;
    for (int r = 0; r < num_rows; r++) {
        double row_max = 0.0;
        for (int b = 0; b < 2; b++) {
            if (hypre_CSRMatrixNumNonzeros(blocks[b]) == 0) {
                continue;
            }
            for (HYPRE_Int k = hypre_CSRMatrixI(blocks[b])[r];
                 k < hypre_CSRMatrixI(blocks[b])[r + 1];
                 k++) {
                row_max = std::max(row_max, std::abs(hypre_CSRMatrixData(blocks[b])[k]));
            }
        }
        for (int b = 0; b < 2; b++) {
            if (hypre_CSRMatrixNumNonzeros(blocks[b]) == 0) {
                continue;
            }
            for (HYPRE_Int k = hypre_CSRMatrixI(blocks[b])[r];
                 k < hypre_CSRMatrixI(blocks[b])[r + 1];
                 k++) {
                const double v = hypre_CSRMatrixData(blocks[b])[k];
                if (v != 0.0 && std::abs(v) >= relative_tolerance * row_max) {
                    const HYPRE_Int j = hypre_CSRMatrixJ(blocks[b])[k];
                    J.Append(b == 0 ? first_col + j : col_map[j]);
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

/**
 * @brief A + beta B with hypre's result, using only the memory of the result
 *
 * The same matrix as `mfem::Add(1.0, A, beta, B)` (`hypre_ParCSRMatrixAdd`), entry for entry and
 * in the same order: on a GPU, rows sorted by column, entries in the same place summed as a +
 * beta b, and the offd column map the sorted union of A's and B's. hypre's device sum
 * (hypreDevice_CSRSpAdd) expands both matrices into (row, column, value) triplets, sorts them and
 * compacts them into a copy: 32 bytes of workspace per entry of A and B, besides the 12 per entry
 * of the result, so for K_e-sized matrices about three more K_e alive at once. Here each row is
 * merged and sorted in place in the result, so only the result is allocated (and one integer per
 * row). With hypre on the host this calls `mfem::Add()` (hypre's host sum orders the entries
 * differently and needs no such workspace).
 *
 * Every row of A and of B holds each column at most once, as hypre's products and sums do. B
 * is scaled by beta in place (it is a temporary at the callers). A and B have the same row and
 * column partitions. Per Newton step: the periodic solvers' K_gamma = K_e + gamma C^T S^-1 C and
 * the condensed matrix's missing non-mortar diagonal.
 */
std::unique_ptr<mfem::HypreParMatrix>
AddMatrices(const mfem::HypreParMatrix& A, double beta, mfem::HypreParMatrix& B);

/**
 * @brief Bytes a hypre matrix holds on this rank: the diag and offd CSR arrays (values, column
 *        indices, row offsets), the local transposes of both that hypre keeps once the matrix
 *        has been applied transposed on a GPU (`hypre_ParCSRMatrixLocalTranspose()`, through
 *        `HypreParMatrix::EnsureMultTranspose()`), the offd column map and the send map of the
 *        communication package
 *
 * Reads only sizes, so the matrix may live in either memory space. A null pointer counts 0.
 * Not counted: the communication package's receive-side arrays and hypre's device buffers.
 * Memory diagnostics only (SystemDriver's periodic memory report).
 */
inline std::size_t MatrixBytes(const mfem::HypreParMatrix* A) {
    if (A == nullptr) {
        return 0;
    }
    hypre_ParCSRMatrix* h = *const_cast<mfem::HypreParMatrix*>(A);
    std::size_t bytes = 0;
    for (hypre_CSRMatrix* block : {hypre_ParCSRMatrixDiag(h),
                                   hypre_ParCSRMatrixOffd(h),
                                   hypre_ParCSRMatrixDiagT(h),
                                   hypre_ParCSRMatrixOffdT(h)}) {
        if (block == nullptr) {
            continue;
        }
        const std::size_t nnz = static_cast<std::size_t>(hypre_CSRMatrixNumNonzeros(block));
        const std::size_t rows = static_cast<std::size_t>(hypre_CSRMatrixNumRows(block));
        bytes += nnz * (sizeof(HYPRE_Complex) + sizeof(HYPRE_Int)) + (rows + 1) * sizeof(HYPRE_Int);
    }
    bytes += static_cast<std::size_t>(hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(h))) *
             sizeof(HYPRE_BigInt);
    if (hypre_ParCSRCommPkg* pkg = hypre_ParCSRMatrixCommPkg(h)) {
        const int sends = hypre_ParCSRCommPkgNumSends(pkg);
        bytes += static_cast<std::size_t>(hypre_ParCSRCommPkgSendMapStart(pkg, sends)) *
                 sizeof(HYPRE_Int);
    }
    return bytes;
}

/// Bytes of a vector's allocation (memory diagnostics)
inline std::size_t VectorBytes(const mfem::Vector& v) {
    return static_cast<std::size_t>(v.Capacity()) * sizeof(double);
}

} // namespace exaconstit::periodic
