/**
 * @file test_block_jacobi.cpp
 * @brief Checks the nodal block Jacobi mode of MechOperatorJacobiSmoother
 *
 * MechOperatorJacobiSmoother::SetupBlocks takes the 3x3 block B_n of every node n as three
 * shifted diagonals (entry (node n, component c) of shift s is B_n(c, (c + s) mod 3)), puts
 * identity rows and columns at the essential dofs, and inverts each block; Mult then applies
 * y = damping B_n^-1 x node by node. The test builds random, non-symmetric blocks, applies the
 * smoother to a random vector and compares the result with the blocks inverted by
 * mfem::DenseMatrix, for true dofs ordered by nodes and by vdim. It also checks that y may be
 * the same vector as x.
 */

#include "fem_operators/mechanics_operator_ext.hpp"

#include "mfem.hpp"

#include <random>
#include <vector>

#include <gtest/gtest.h>

namespace {

/** @brief True dof of component c of node n */
int TrueDof(const int n, const int c, const int nnodes, const bool by_vdim) {
    return by_vdim ? 3 * n + c : n + nnodes * c;
}

class BlockJacobiTest : public ::testing::TestWithParam<bool> {};

/** @brief y = damping B_n^-1 x node by node, with identity rows and columns at essential dofs */
TEST_P(BlockJacobiTest, InvertsNodeBlocks) {
    const bool by_vdim = GetParam();
    const int nnodes = 5;
    const int ndofs = 3 * nnodes;
    const double damping = 0.8;
    std::mt19937 gen(3);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    // Random non-symmetric blocks with a dominant diagonal
    std::vector<mfem::DenseMatrix> blocks(nnodes, mfem::DenseMatrix(3));
    for (auto& block : blocks) {
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                block(c, d) = dist(gen) + (c == d ? 4.0 : 0.0);
            }
        }
    }
    // Essential dofs: component 1 of node 0 and component 2 of node 3
    mfem::Array<int> ess_tdofs({TrueDof(0, 1, nnodes, by_vdim), TrueDof(3, 2, nnodes, by_vdim)});

    // The blocks as three shifted diagonals
    mfem::Vector node_blocks(3 * ndofs);
    for (int n = 0; n < nnodes; n++) {
        for (int c = 0; c < 3; c++) {
            for (int shift = 0; shift < 3; shift++) {
                node_blocks(shift * ndofs +
                            TrueDof(n, c, nnodes, by_vdim)) = blocks[n](c, (c + shift) % 3);
            }
        }
    }

    mfem::Vector diag(ndofs);
    diag = 1.0;
    MechOperatorJacobiSmoother smoother(diag, ess_tdofs, damping);
    smoother.SetupBlocks(node_blocks, by_vdim);

    mfem::Vector x(ndofs), y(ndofs), y_ref(ndofs);
    for (int i = 0; i < ndofs; i++) {
        x(i) = dist(gen);
    }
    smoother.Mult(x, y);

    // Reference: identity rows and columns at the essential dofs, then the inverse
    for (int n = 0; n < nnodes; n++) {
        mfem::DenseMatrix block(blocks[n]);
        for (int c = 0; c < 3; c++) {
            if (ess_tdofs.Find(TrueDof(n, c, nnodes, by_vdim)) >= 0) {
                for (int d = 0; d < 3; d++) {
                    block(c, d) = 0.0;
                    block(d, c) = 0.0;
                }
                block(c, c) = 1.0;
            }
        }
        block.Invert();
        for (int c = 0; c < 3; c++) {
            double sum = 0.0;
            for (int d = 0; d < 3; d++) {
                sum += block(c, d) * x(TrueDof(n, d, nnodes, by_vdim));
            }
            y_ref(TrueDof(n, c, nnodes, by_vdim)) = damping * sum;
        }
    }
    y_ref -= y;
    EXPECT_LE(y_ref.Normlinf(), 1e-13 * y.Normlinf());

    // The output may be the same vector as the input
    mfem::Vector x_in_place(x);
    smoother.Mult(x_in_place, x_in_place);
    x_in_place -= y;
    EXPECT_EQ(x_in_place.Normlinf(), 0.0);
}

INSTANTIATE_TEST_SUITE_P(Orderings,
                         BlockJacobiTest,
                         ::testing::Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "by_vdim" : "by_nodes";
                         });

} // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
