/**
 * @file test_hypre_matrix_utils.cpp
 * @brief Checks the hypre matrix helpers of the periodic solvers (periodic_bcs/hypre_matrix_utils)
 *
 * - AddMatrices(A, beta, B) is the matrix of mfem::Add(1.0, A, beta, B), entry for entry and in
 *   the same order (the same row offsets, columns, values bit for bit and offd column map): for
 *   a stiffness plus a matrix with couplings it lacks (new offd columns at several ranks), with
 *   beta = 1 and another beta, and for a matrix with empty rows plus a diagonal matrix (the
 *   condensed matrix's missing non-mortar diagonal on a GPU). Meaningful with hypre on a GPU
 *   (the GPU runs of the periodic unit tests), where AddMatrices has its own sum; on the host it
 *   calls mfem::Add.
 * - MatrixBytes() of a diagonal matrix is the hand count of its CSR arrays.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='PeriodicMatrixUtils.*'
 */
#include "mfem.hpp"

#include <cmath>
#include <limits>
#include <memory>

#include "periodic_bcs/hypre_matrix_utils.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

/// Vector-diffusion stiffness of a 4 x 4 x 4 hex box, order 1, three components (byNODES)
struct Stiffness {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::HypreParMatrix> K;
};

Stiffness MakeStiffness() {
    Stiffness s;
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(4, 4, 4, mfem::Element::HEXAHEDRON);
    s.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
    s.fec = std::make_unique<mfem::H1_FECollection>(1, 3);
    s.fes = std::make_unique<mfem::ParFiniteElementSpace>(s.mesh.get(), s.fec.get(), 3);
    mfem::ParBilinearForm a(s.fes.get());
    a.AddDomainIntegrator(new mfem::VectorDiffusionIntegrator());
    a.AddDomainIntegrator(new mfem::VectorMassIntegrator());
    a.Assemble();
    a.Finalize();
    s.K.reset(a.ParallelAssemble());
    return s;
}

/// Same row offsets, columns and values (bitwise) in diag and offd, and the same offd column map
void ExpectSameMatrix(const mfem::HypreParMatrix& expected, const mfem::HypreParMatrix& actual) {
    expected.HostRead();
    actual.HostRead();
    hypre_ParCSRMatrix* e = const_cast<mfem::HypreParMatrix&>(expected);
    hypre_ParCSRMatrix* a = const_cast<mfem::HypreParMatrix&>(actual);
    const char* names[2] = {"diag", "offd"};
    hypre_CSRMatrix* e_blocks[2] = {hypre_ParCSRMatrixDiag(e), hypre_ParCSRMatrixOffd(e)};
    hypre_CSRMatrix* a_blocks[2] = {hypre_ParCSRMatrixDiag(a), hypre_ParCSRMatrixOffd(a)};
    for (int b = 0; b < 2; b++) {
        const int rows = hypre_CSRMatrixNumRows(e_blocks[b]);
        const int nnz = hypre_CSRMatrixNumNonzeros(e_blocks[b]);
        ASSERT_EQ(hypre_CSRMatrixNumRows(a_blocks[b]), rows) << names[b];
        ASSERT_EQ(hypre_CSRMatrixNumCols(a_blocks[b]), hypre_CSRMatrixNumCols(e_blocks[b]))
            << names[b];
        ASSERT_EQ(hypre_CSRMatrixNumNonzeros(a_blocks[b]), nnz) << names[b];
        if (nnz == 0) {
            continue;
        }
        int different = 0;
        for (int i = 0; i <= rows; i++) {
            different += hypre_CSRMatrixI(a_blocks[b])[i] != hypre_CSRMatrixI(e_blocks[b])[i];
        }
        for (int k = 0; k < nnz; k++) {
            different += hypre_CSRMatrixJ(a_blocks[b])[k] != hypre_CSRMatrixJ(e_blocks[b])[k];
            // Bitwise: the same sums in the same order
            different += hypre_CSRMatrixData(a_blocks[b])[k] != hypre_CSRMatrixData(e_blocks[b])[k];
        }
        EXPECT_EQ(different, 0) << names[b] << ": entries differing from mfem::Add";
    }
    const int cols = hypre_CSRMatrixNumCols(e_blocks[1]);
    for (int j = 0; j < cols; j++) {
        EXPECT_EQ(hypre_ParCSRMatrixColMapOffd(a)[j], hypre_ParCSRMatrixColMapOffd(e)[j]);
    }
}

TEST(PeriodicMatrixUtils, AddMatricesIsHypresSum) {
    Stiffness s = MakeStiffness();
    // K K: the two-ring stencil, couplings (and offd columns) K does not have, as C^T S^-1 C
    // couples opposite faces
    std::unique_ptr<mfem::HypreParMatrix> KK(mfem::ParMult(s.K.get(), s.K.get(), true));
    for (const double beta : {1.0, 0.37}) {
        mfem::HypreParMatrix B_ref(*KK), B(*KK);
        std::unique_ptr<mfem::HypreParMatrix> expected(mfem::Add(1.0, *s.K, beta, B_ref));
        std::unique_ptr<mfem::HypreParMatrix> actual = AddMatrices(*s.K, beta, B);
        SCOPED_TRACE("beta = " + std::to_string(beta));
        ExpectSameMatrix(*expected, *actual);
    }
}

TEST(PeriodicMatrixUtils, AddMatricesFillsEmptyRows) {
    // A matrix with empty rows (every third), plus a diagonal matrix with values on those rows
    // and 0 elsewhere: what the condensed solver adds when a non-mortar row stores no diagonal
    Stiffness s = MakeStiffness();
    mfem::HypreParMatrix zeroed(*s.K);
    zeroed.HostReadWrite();
    {
        hypre_ParCSRMatrix* h = zeroed;
        for (hypre_CSRMatrix* block : {hypre_ParCSRMatrixDiag(h), hypre_ParCSRMatrixOffd(h)}) {
            if (hypre_CSRMatrixNumNonzeros(block) == 0) {
                continue;
            }
            for (int i = 0; i < hypre_CSRMatrixNumRows(block); i++) {
                for (int k = hypre_CSRMatrixI(block)[i]; k < hypre_CSRMatrixI(block)[i + 1]; k++) {
                    hypre_CSRMatrixData(block)[k] *= (i % 3 == 0) ? 0.0 : 1.0;
                }
            }
        }
    }
    std::unique_ptr<mfem::HypreParMatrix> A = DropEntriesBelow(zeroed,
                                                               std::numeric_limits<double>::min());
    mfem::Vector d(A->Height());
    for (int i = 0; i < d.Size(); i++) {
        d(i) = (i % 3 == 0) ? 1.0 + 0.1 * std::sin(i) : 0.0;
    }
    std::unique_ptr<mfem::HypreParMatrix> D_ref = DiagonalMatrix(
        A->GetComm(), d, A->RowPart(), A->GetGlobalNumRows());
    std::unique_ptr<mfem::HypreParMatrix> D = DiagonalMatrix(
        A->GetComm(), d, A->RowPart(), A->GetGlobalNumRows());
    std::unique_ptr<mfem::HypreParMatrix> expected(mfem::Add(1.0, *A, 1.0, *D_ref));
    std::unique_ptr<mfem::HypreParMatrix> actual = AddMatrices(*A, 1.0, *D);
    ExpectSameMatrix(*expected, *actual);
}

TEST(PeriodicMatrixUtils, MatrixBytesOfADiagonalMatrix) {
    // n rows, one entry each: values and columns (12 bytes per entry), and row offsets of diag
    // and of the empty offd (4 bytes per row + 1 each); no offd column, nothing to send
    const int n = 10 + mfem::Mpi::WorldRank();
    HYPRE_BigInt first = 0;
    HYPRE_BigInt local = n;
    MPI_Exscan(&local, &first, 1, HYPRE_MPI_BIG_INT, MPI_SUM, MPI_COMM_WORLD);
    if (mfem::Mpi::WorldRank() == 0) {
        first = 0;
    }
    HYPRE_BigInt global = 0;
    MPI_Allreduce(&local, &global, 1, HYPRE_MPI_BIG_INT, MPI_SUM, MPI_COMM_WORLD);
    const HYPRE_BigInt row_part[2] = {first, first + n};
    mfem::Vector d(n);
    d = 2.0;
    std::unique_ptr<mfem::HypreParMatrix> D = DiagonalMatrix(MPI_COMM_WORLD, d, row_part, global);
    const std::size_t expected = static_cast<std::size_t>(n) *
                                     (sizeof(HYPRE_Complex) + sizeof(HYPRE_Int)) +
                                 2 * static_cast<std::size_t>(n + 1) * sizeof(HYPRE_Int);
    EXPECT_EQ(MatrixBytes(D.get()), expected);
    EXPECT_EQ(MatrixBytes(nullptr), 0u);
}

} // namespace
