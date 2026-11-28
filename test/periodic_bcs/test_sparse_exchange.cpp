/**
 * @file test_sparse_exchange.cpp
 * @brief Checks SparseExchange (src/periodic_bcs/sparse_exchange.hpp), the NBX message exchange
 *
 * Every rank builds the same deterministic pattern of who sends what to whom, so each rank knows
 * which messages it must receive. The pattern has ranks that send nothing, ranks that receive
 * nothing, messages to self, empty messages (which must not be delivered) and messages of different
 * lengths, over three rounds in a row on the same communicator. (Whether a round can pick up a
 * message of the next one depends on timing that a test cannot force; SparseExchange prevents it by
 * running each call on its own duplicated communicator.) MessageReader reads back mixed types.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 4 exaconstit_tests --gtest_filter='SparseExchange.*'
 */
#include "mfem.hpp"

#include "periodic_bcs/sparse_exchange.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::AppendToMessage;
using exaconstit::periodic::MessageReader;
using exaconstit::periodic::SparseExchange;

/// Number of values rank `src` sends to rank `dst` in a round (0 = no message)
int MessageLength(int src, int dst, int nranks, int round) {
    if (src % 3 == 2) {
        return 0; // these ranks send nothing
    }
    if (dst == (src + 1 + round) % nranks || dst == (3 * src) % nranks) {
        return 1 + (src + 2 * dst + round) % 5;
    }
    return 0;
}

TEST(SparseExchange, DeliversExactlyTheSentMessages) {
    MPI_Comm comm;
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nranks);
    for (int round = 0; round < 3; round++) {
        std::map<int, std::vector<char>> sends;
        for (int dst = 0; dst < nranks; dst++) {
            const int n = MessageLength(rank, dst, nranks, round);
            std::vector<char>& m = sends[dst]; // also creates empty messages, which must be skipped
            for (int k = 0; k < n; k++) {
                AppendToMessage(m, rank);
                AppendToMessage(m, 0.5 * dst + k + 100.0 * round);
            }
        }
        const auto received = SparseExchange(comm, sends);
        int expected_sources = 0;
        for (int src = 0; src < nranks; src++) {
            const int n = MessageLength(src, rank, nranks, round);
            if (n == 0) {
                EXPECT_EQ(received.count(src), 0u) << "round " << round << " src " << src;
                continue;
            }
            expected_sources++;
            ASSERT_EQ(received.count(src), 1u) << "round " << round << " src " << src;
            MessageReader reader(received.at(src));
            for (int k = 0; k < n; k++) {
                EXPECT_EQ(reader.Read<int>(), src);
                EXPECT_EQ(reader.Read<double>(), 0.5 * rank + k + 100.0 * round);
            }
            EXPECT_TRUE(reader.AtEnd());
        }
        EXPECT_EQ(static_cast<int>(received.size()), expected_sources);
    }
    MPI_Comm_free(&comm);
}

} // namespace
