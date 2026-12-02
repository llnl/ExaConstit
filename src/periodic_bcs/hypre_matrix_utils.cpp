#include "periodic_bcs/hypre_matrix_utils.hpp"

#include <algorithm>
#include <tuple>
#include <vector>

namespace exaconstit::periodic {

namespace {

/// One CSR block of A + B, with the column indices of both mapped into the block of C
struct BlockSum {
    const HYPRE_Int* a_rows;
    const HYPRE_Int* a_cols;
    const HYPRE_Complex* a_values;
    /// Column of C of each column of A's block (nullptr: the same index)
    const HYPRE_Int* a_to_c;
    const HYPRE_Int* b_rows;
    const HYPRE_Int* b_cols;
    const HYPRE_Complex* b_values;
    /// Column of C of each column of B's block (nullptr: the same index)
    const HYPRE_Int* b_to_c;
};

/**
 * @brief The CSR block of A + B: rows sorted by column, entries with the same column summed in
 *        the order A, then B (that of hypre's device sum, hypreDevice_CSRSpAdd)
 *
 * Two kernels over the rows: the size of each row of the sum, then its entries, which are sorted
 * in place by insertion (rows are short: a stencil plus the periodic couplings). Only the result
 * is allocated, in `location`, which hypre then owns.
 */
hypre_CSRMatrix* AddBlocks(const BlockSum& s,
                           int num_rows,
                           int num_cols,
                           int a_nnz,
                           int b_nnz,
                           HYPRE_MemoryLocation location) {
    hypre_CSRMatrix* c = hypre_CSRMatrixCreate(num_rows, num_cols, 0);
    hypre_CSRMatrixMemoryLocation(c) = location;
    HYPRE_Int* c_rows = hypre_CTAlloc(HYPRE_Int, num_rows + 1, location);
    hypre_CSRMatrixI(c) = c_rows;
    if (num_rows == 0 || a_nnz + b_nnz == 0) {
        return c;
    }
    const bool on_device = mfem::HypreUsingGPU();
    // Row sizes: A's entries plus the entries of B in a column that neither A's row nor an
    // earlier entry of B's row has
    mfem::Array<int> row_size(num_rows);
    {
        auto size = row_size.Write(on_device);
        const BlockSum t = s;
        mfem::hypre_forall(num_rows, [=] MFEM_HOST_DEVICE(int i) {
            auto a_col = [&](HYPRE_Int k) {
                return t.a_to_c ? t.a_to_c[t.a_cols[k]] : t.a_cols[k];
            };
            auto b_col = [&](HYPRE_Int k) {
                return t.b_to_c ? t.b_to_c[t.b_cols[k]] : t.b_cols[k];
            };
            const HYPRE_Int a_begin = t.a_rows ? t.a_rows[i] : 0;
            const HYPRE_Int a_end = t.a_rows ? t.a_rows[i + 1] : 0;
            const HYPRE_Int b_begin = t.b_rows ? t.b_rows[i] : 0;
            const HYPRE_Int b_end = t.b_rows ? t.b_rows[i + 1] : 0;
            int n = a_end - a_begin;
            for (HYPRE_Int k = b_begin; k < b_end; k++) {
                const HYPRE_Int col = b_col(k);
                bool found = false;
                for (HYPRE_Int m = a_begin; m < a_end && !found; m++) {
                    found = a_col(m) == col;
                }
                for (HYPRE_Int m = b_begin; m < k && !found; m++) {
                    found = b_col(m) == col;
                }
                n += found ? 0 : 1;
            }
            size[i] = n;
        });
    }
    // Row offsets: a scan on the host (one integer per row each way)
    {
        const int* size = row_size.HostRead();
        std::vector<HYPRE_Int> offsets(num_rows + 1);
        offsets[0] = 0;
        for (int i = 0; i < num_rows; i++) {
            offsets[i + 1] = offsets[i] + size[i];
        }
        hypre_TMemcpy(c_rows, offsets.data(), HYPRE_Int, num_rows + 1, location, HYPRE_MEMORY_HOST);
        hypre_CSRMatrixNumNonzeros(c) = offsets[num_rows];
    }
    const int c_nnz = hypre_CSRMatrixNumNonzeros(c);
    HYPRE_Int* c_cols = hypre_TAlloc(HYPRE_Int, c_nnz, location);
    HYPRE_Complex* c_values = hypre_TAlloc(HYPRE_Complex, c_nnz, location);
    hypre_CSRMatrixJ(c) = c_cols;
    hypre_CSRMatrixData(c) = c_values;
    const BlockSum t = s;
    mfem::hypre_forall(num_rows, [=] MFEM_HOST_DEVICE(int i) {
        auto a_col = [&](HYPRE_Int k) {
            return t.a_to_c ? t.a_to_c[t.a_cols[k]] : t.a_cols[k];
        };
        auto b_col = [&](HYPRE_Int k) {
            return t.b_to_c ? t.b_to_c[t.b_cols[k]] : t.b_cols[k];
        };
        HYPRE_Int* cols = c_cols + c_rows[i];
        HYPRE_Complex* values = c_values + c_rows[i];
        int n = 0;
        if (t.a_rows) {
            for (HYPRE_Int m = t.a_rows[i]; m < t.a_rows[i + 1]; m++, n++) {
                cols[n] = a_col(m);
                values[n] = t.a_values[m];
            }
        }
        if (t.b_rows) {
            for (HYPRE_Int k = t.b_rows[i]; k < t.b_rows[i + 1]; k++) {
                const HYPRE_Int col = b_col(k);
                int p = 0;
                while (p < n && cols[p] != col) {
                    p++;
                }
                if (p < n) {
                    values[p] += t.b_values[k];
                } else {
                    cols[n] = col;
                    values[n] = t.b_values[k];
                    n++;
                }
            }
        }
        // Columns are distinct now: any sort gives the order of hypre's stable sort
        for (int p = 1; p < n; p++) {
            const HYPRE_Int col = cols[p];
            const HYPRE_Complex value = values[p];
            int q = p - 1;
            while (q >= 0 && cols[q] > col) {
                cols[q + 1] = cols[q];
                values[q + 1] = values[q];
                q--;
            }
            cols[q + 1] = col;
            values[q + 1] = value;
        }
    });
    // The column maps of the caller's offd block are freed when it returns
    MFEM_DEVICE_SYNC;
    return c;
}

} // namespace

std::unique_ptr<mfem::HypreParMatrix>
AddMatrices(const mfem::HypreParMatrix& A, double beta, mfem::HypreParMatrix& B) {
    if (!mfem::HypreUsingGPU()) {
        return std::unique_ptr<mfem::HypreParMatrix>(mfem::Add(1.0, A, beta, B));
    }
    // hypre scales B into a copy before the sum (hypreDevice_ComplexScalen); scaling in place, in
    // its own kernel, gives the same products and keeps them out of a fused multiply-add
    if (beta != 1.0) {
        ForEachRowEntry(B, [=] MFEM_HOST_DEVICE(int, double& v) {
            v *= beta;
        });
    }
    A.HypreRead();
    B.HypreRead();
    hypre_ParCSRMatrix* a = A;
    hypre_ParCSRMatrix* b = B;
    const HYPRE_MemoryLocation location = hypre_ParCSRMatrixMemoryLocation(a);
    const hypre_CSRMatrix* a_diag = hypre_ParCSRMatrixDiag(a);
    const hypre_CSRMatrix* b_diag = hypre_ParCSRMatrixDiag(b);
    const hypre_CSRMatrix* a_offd = hypre_ParCSRMatrixOffd(a);
    const hypre_CSRMatrix* b_offd = hypre_ParCSRMatrixOffd(b);
    const int num_rows = hypre_CSRMatrixNumRows(a_diag);
    MFEM_VERIFY(hypre_CSRMatrixNumRows(b_diag) == num_rows &&
                    hypre_CSRMatrixNumCols(b_diag) == hypre_CSRMatrixNumCols(a_diag),
                "AddMatrices: A and B need the same row and column partitions");

    auto block = [](const hypre_CSRMatrix* m) {
        // An empty block may have no row offsets (hypre skips them for 0 entries)
        const bool rows = hypre_CSRMatrixNumNonzeros(m) > 0;
        return std::make_tuple(
            rows ? hypre_CSRMatrixI(m) : nullptr, hypre_CSRMatrixJ(m), hypre_CSRMatrixData(m));
    };
    BlockSum diag_sum{};
    std::tie(diag_sum.a_rows, diag_sum.a_cols, diag_sum.a_values) = block(a_diag);
    std::tie(diag_sum.b_rows, diag_sum.b_cols, diag_sum.b_values) = block(b_diag);
    hypre_CSRMatrix* c_diag = AddBlocks(diag_sum,
                                        num_rows,
                                        hypre_CSRMatrixNumCols(a_diag),
                                        hypre_CSRMatrixNumNonzeros(a_diag),
                                        hypre_CSRMatrixNumNonzeros(b_diag),
                                        location);

    // offd: the column map of C is the sorted union of those of A and B (hypre's, on one rank an
    // empty block)
    int num_procs = 1;
    MPI_Comm_size(A.GetComm(), &num_procs);
    std::vector<HYPRE_BigInt> c_map;
    hypre_CSRMatrix* c_offd = nullptr;
    if (num_procs > 1) {
        const int a_cols = hypre_CSRMatrixNumCols(a_offd);
        const int b_cols = hypre_CSRMatrixNumCols(b_offd);
        const HYPRE_BigInt* a_map = hypre_ParCSRMatrixColMapOffd(a);
        const HYPRE_BigInt* b_map = hypre_ParCSRMatrixColMapOffd(b);
        c_map.assign(a_map, a_map + a_cols);
        c_map.insert(c_map.end(), b_map, b_map + b_cols);
        std::sort(c_map.begin(), c_map.end());
        c_map.erase(std::unique(c_map.begin(), c_map.end()), c_map.end());
        mfem::Array<int> a_to_c(a_cols), b_to_c(b_cols);
        for (int j = 0; j < a_cols; j++) {
            a_to_c[j] = static_cast<int>(std::lower_bound(c_map.begin(), c_map.end(), a_map[j]) -
                                         c_map.begin());
        }
        for (int j = 0; j < b_cols; j++) {
            b_to_c[j] = static_cast<int>(std::lower_bound(c_map.begin(), c_map.end(), b_map[j]) -
                                         c_map.begin());
        }
        BlockSum offd_sum{};
        std::tie(offd_sum.a_rows, offd_sum.a_cols, offd_sum.a_values) = block(a_offd);
        std::tie(offd_sum.b_rows, offd_sum.b_cols, offd_sum.b_values) = block(b_offd);
        offd_sum.a_to_c = a_to_c.Read(true);
        offd_sum.b_to_c = b_to_c.Read(true);
        c_offd = AddBlocks(offd_sum,
                           num_rows,
                           static_cast<int>(c_map.size()),
                           hypre_CSRMatrixNumNonzeros(a_offd),
                           hypre_CSRMatrixNumNonzeros(b_offd),
                           location);
    } else {
        c_offd = hypre_CSRMatrixCreate(num_rows, 0, 0);
        hypre_CSRMatrixInitialize_v2(c_offd, 0, location);
    }

    const int num_cols_offd = static_cast<int>(c_map.size());
    hypre_ParCSRMatrix* c = hypre_ParCSRMatrixCreate(A.GetComm(),
                                                     hypre_ParCSRMatrixGlobalNumRows(a),
                                                     hypre_ParCSRMatrixGlobalNumCols(a),
                                                     hypre_ParCSRMatrixRowStarts(a),
                                                     hypre_ParCSRMatrixColStarts(a),
                                                     num_cols_offd,
                                                     hypre_CSRMatrixNumNonzeros(c_diag),
                                                     hypre_CSRMatrixNumNonzeros(c_offd));
    hypre_CSRMatrixDestroy(hypre_ParCSRMatrixDiag(c));
    hypre_CSRMatrixDestroy(hypre_ParCSRMatrixOffd(c));
    hypre_ParCSRMatrixDiag(c) = c_diag;
    hypre_ParCSRMatrixOffd(c) = c_offd;
    if (num_cols_offd > 0) {
        hypre_ParCSRMatrixColMapOffd(c) = hypre_TAlloc(
            HYPRE_BigInt, num_cols_offd, HYPRE_MEMORY_HOST);
        std::copy(c_map.begin(), c_map.end(), hypre_ParCSRMatrixColMapOffd(c));
        hypre_ParCSRMatrixDeviceColMapOffd(c) = hypre_TAlloc(HYPRE_BigInt, num_cols_offd, location);
        hypre_TMemcpy(hypre_ParCSRMatrixDeviceColMapOffd(c),
                      c_map.data(),
                      HYPRE_BigInt,
                      num_cols_offd,
                      location,
                      HYPRE_MEMORY_HOST);
    }
    hypre_ParCSRMatrixSetNumNonzeros(c);
    hypre_ParCSRMatrixDNumNonzeros(c) = static_cast<HYPRE_Real>(hypre_ParCSRMatrixNumNonzeros(c));
    hypre_MatvecCommPkgCreate(c);
    return std::make_unique<mfem::HypreParMatrix>(c);
}

} // namespace exaconstit::periodic
