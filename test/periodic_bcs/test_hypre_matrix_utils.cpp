/**
 * @file test_hypre_matrix_utils.cpp
 * @brief Checks the hypre matrix helpers of the periodic solvers (periodic_bcs/hypre_matrix_utils)
 *
 * MatrixBytes() of a diagonal matrix is the hand count of its CSR arrays. (The sums of hypre
 * matrices the periodic solvers form use mfem::AddLowMemory(), tested in MFEM's
 * tests/unit/linalg/test_matrix_hypre.cpp.)
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='PeriodicMatrixUtils.*'
 */
#include "mfem.hpp"

#include <memory>

#include "periodic_bcs/hypre_matrix_utils.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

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
