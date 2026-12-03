/**
 * @file test_memory_report.cpp
 * @brief Checks the memory report helpers (src/utilities/memory_report.hpp)
 *
 * - The rule that turns the report on: CaliperIsRunning() is false in a build without Caliper,
 *   and in a Caliper build exactly while a Caliper channel is active (the test creates one, as
 *   CALI_CONFIG would).
 * - MemoryReport::Print(): min / mean / max over the ranks of known per-rank values, in MiB for
 *   byte lines, "not counted" lines, and output on rank 0 only.
 * - The byte counts of a sparse matrix and the Krylov work vector counts.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='MemoryReport.*'
 * Run it without a Caliper configuration in the environment (no CALI_CONFIG).
 */
#include "utilities/memory_report.hpp"

#include "mfem.hpp"

#ifdef HAVE_CALIPER
#include "caliper/cali.h"
#endif

#include <iomanip>
#include <regex>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

namespace {

using namespace exaconstit::memory;

TEST(MemoryReport, OnlyWhileCaliperRuns) {
#ifdef HAVE_CALIPER
    EXPECT_FALSE(CaliperIsRunning()) << "run without CALI_CONFIG or another Caliper configuration";
    const char* settings[][2] = {{"CALI_SERVICES_ENABLE", "event"}, {nullptr, nullptr}};
    cali_configset_t config = cali_create_configset(settings);
    const cali_id_t channel = cali_create_channel("memory_report_test", 0, config);
    cali_delete_configset(config);
    EXPECT_TRUE(CaliperIsRunning());
    cali_deactivate_channel(channel);
    EXPECT_FALSE(CaliperIsRunning());
    cali_delete_channel(channel);
#else
    EXPECT_FALSE(CaliperIsRunning());
#endif
}

TEST(MemoryReport, PrintsMinMeanMaxOverRanks) {
    const int rank = mfem::Mpi::WorldRank();
    const int ranks = mfem::Mpi::WorldSize();
    MemoryReport report;
    report.AddCount("things", 10.0 * (rank + 1));
    report.AddHeading("a heading");
    report.AddBytes("stuff", (rank + 1) * 1024.0 * 1024.0);
    report.AddNotCounted("other stuff");
    std::ostringstream os;
    report.Print(MPI_COMM_WORLD, os, "Test report");
    if (rank != 0) {
        EXPECT_TRUE(os.str().empty());
        return;
    }
    // One space between fields, so the test does not depend on the column widths
    const std::string text = std::regex_replace(os.str(), std::regex(" +"), " ");
    std::ostringstream counts, mib;
    counts << std::fixed << std::setprecision(0) << "things 10 / " << 5.0 * (ranks + 1) << " / "
           << 10 * ranks << "\n";
    mib << std::fixed << std::setprecision(2) << "stuff (MiB) 1.00 / " << 0.5 * (ranks + 1) << " / "
        << static_cast<double>(ranks) << "\n";
    EXPECT_NE(text.find("Test report (min / mean / max over " + std::to_string(ranks) +
                        " ranks; MiB = 2^20 bytes):\n"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find(counts.str()), std::string::npos) << text;
    EXPECT_NE(text.find(" a heading\n"), std::string::npos) << text;
    EXPECT_NE(text.find(mib.str()), std::string::npos) << text;
    EXPECT_NE(text.find("other stuff not counted\n"), std::string::npos) << text;
}

TEST(MemoryReport, ByteAndVectorCounts) {
    // 3 x 3 identity: 3 entries of value and column (12 bytes each) and 4 row offsets
    mfem::SparseMatrix identity(3, 3);
    for (int i = 0; i < 3; i++) {
        identity.Set(i, i, 1.0);
    }
    identity.Finalize();
    EXPECT_EQ(SparseMatrixBytes(&identity), 3 * (sizeof(double) + sizeof(int)) + 4 * sizeof(int));
    EXPECT_EQ(SparseMatrixBytes(nullptr), 0u);

    mfem::Vector v(7);
    EXPECT_EQ(VectorBytes(v), 7 * sizeof(double));

    mfem::CGSolver cg(MPI_COMM_WORLD);
    mfem::MINRESSolver minres(MPI_COMM_WORLD);
    mfem::BiCGSTABSolver bicgstab(MPI_COMM_WORLD);
    mfem::GMRESSolver gmres(MPI_COMM_WORLD);
    EXPECT_EQ(KrylovWorkVectorCount(&cg), 3);
    EXPECT_EQ(KrylovWorkVectorCount(&minres), 6);
    EXPECT_EQ(KrylovWorkVectorCount(&bicgstab), 8);
    EXPECT_EQ(KrylovWorkVectorCount(&gmres), 53);
    EXPECT_EQ(KrylovWorkVectorCount(nullptr), -1);
}

} // namespace
