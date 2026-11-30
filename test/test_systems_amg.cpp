/**
 * @file test_systems_amg.cpp
 * @brief SystemsBoomerAMG (src/solvers/systems_amg.hpp) keeps hypre's velocity component map
 *
 * MFEM's HypreBoomerAMG::SetSystemsOptions() builds the map from each DOF to its velocity
 * component from the operator's height at the time of the call, and SetOperator() resets the hypre
 * object. Called before the first SetOperator(), as ExaConstit did, hypre got no map and assumed
 * interleaved (byVDIM) components for a byNODES space. SystemsBoomerAMG re-applies the options at
 * every SetOperator(). The test checks the map hypre holds after two operators, and that the CG
 * iterations equal those of an AMG given the options after its operator (the reliable order).
 *
 * In exaconstit_tests: mpirun -np 2 exaconstit_tests --gtest_filter='SystemsAmg*'
 */
#include "solvers/systems_amg.hpp"

#include "mfem.hpp"

#include <_hypre_parcsr_ls.h>
#include <memory>

#include <gtest/gtest.h>

namespace {

struct Elasticity {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::HypreParMatrix> K;
};

/// Linear elasticity on a 6^3 hex box, byNODES, the x = 0 face fixed (two materials)
Elasticity MakeElasticity() {
    Elasticity e;
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(6, 6, 6, mfem::Element::HEXAHEDRON);
    for (int i = 0; i < serial.GetNE(); i++) {
        mfem::Vector c;
        serial.GetElementCenter(i, c);
        serial.SetAttribute(i, c(0) < 0.5 ? 1 : 2);
    }
    serial.SetAttributes();
    e.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
    e.fec = std::make_unique<mfem::H1_FECollection>(1, 3);
    e.fes = std::make_unique<mfem::ParFiniteElementSpace>(
        e.mesh.get(), e.fec.get(), 3, mfem::Ordering::byNODES);
    mfem::Vector lambda_v({1.0e2, 1.0e3}), mu_v({0.5e2, 0.5e3});
    mfem::PWConstCoefficient lambda(lambda_v), mu(mu_v);
    mfem::ParBilinearForm a(e.fes.get());
    a.AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
    a.Assemble();
    a.Finalize();
    e.K.reset(a.ParallelAssemble());
    mfem::Array<int> ess_bdr(e.mesh->bdr_attributes.Max()), ess_tdofs;
    ess_bdr = 0;
    ess_bdr[4] = 1; // x = 0 (MakeCartesian3D numbering)
    e.fes->GetEssentialTrueDofs(ess_bdr, ess_tdofs);
    delete e.K->EliminateRowsCols(ess_tdofs);
    return e;
}

int CgIterations(mfem::HypreParMatrix& K, mfem::Solver& prec) {
    mfem::CGSolver cg(MPI_COMM_WORLD);
    cg.SetRelTol(1e-10);
    cg.SetMaxIter(2000);
    cg.SetPreconditioner(prec);
    cg.SetOperator(K);
    mfem::Vector b(K.Height()), x(K.Height());
    b.Randomize(3 + mfem::Mpi::WorldRank());
    x = 0.0;
    cg.Mult(b, x);
    EXPECT_TRUE(cg.GetConverged());
    return cg.GetNumIterations();
}

TEST(SystemsAmg, KeepsComponentMapAcrossOperators) {
    Elasticity e = MakeElasticity();
    SystemsBoomerAMG amg(3, true);
    amg.SetPrintLevel(0);
    mfem::HypreParMatrix K2(*e.K);
    amg.SetOperator(*e.K);
    amg.SetOperator(K2); // the second operator resets the hypre object
    auto* data = static_cast<hypre_ParAMGData*>(static_cast<void*>(static_cast<HYPRE_Solver>(amg)));
    hypre_IntArray* dof_func = hypre_ParAMGDataDofFunc(data);
    ASSERT_NE(dof_func, nullptr) << "hypre has no component map";
    const int n = K2.Height();
    const int nodes = n / 3;
    if (mfem::HypreUsingGPU()) {
        GTEST_SKIP() << "the map is in device memory with a GPU build of hypre";
    }
    const HYPRE_Int* map = hypre_IntArrayData(dof_func);
    ASSERT_NE(map, nullptr);
    for (int i = 0; i < n; i++) {
        ASSERT_EQ(map[i], i / nodes) << "DOF " << i << ": byNODES component expected";
    }
}

TEST(SystemsAmg, LeanCoarseningSurvivesOperatorChanges) {
    // The periodic setting (aggressive coarsening on the finest level, at most three interpolation
    // entries per row, strength threshold 0.25) must still be in hypre after two operators:
    // SetSystemsOptions(), which SetOperator() re-applies, resets the aggressive coarsening and
    // the threshold (to 0.5)
    Elasticity e = MakeElasticity();
    SystemsBoomerAMG amg(3, true);
    amg.SetPrintLevel(0);
    amg.SetLeanCoarsening(1, 3, 0.25);
    mfem::HypreParMatrix K2(*e.K);
    amg.SetOperator(*e.K);
    amg.SetOperator(K2);
    auto* data = static_cast<hypre_ParAMGData*>(static_cast<void*>(static_cast<HYPRE_Solver>(amg)));
    EXPECT_EQ(hypre_ParAMGDataAggNumLevels(data), 1);
    EXPECT_EQ(hypre_ParAMGDataPMaxElmts(data), 3);
    EXPECT_DOUBLE_EQ(hypre_ParAMGDataStrongThreshold(data), 0.25);
    EXPECT_GT(CgIterations(K2, amg), 0);
}

TEST(SystemsAmg, PeriodicCoarseningPerHypreSpace) {
    // Periodic RVEs: with hypre on the host, the full lean setting (aggressive coarsening, at most
    // three interpolation entries per row, threshold 0.25); with hypre on a GPU, the threshold
    // only, on top of MFEM's GPU defaults (no aggressive coarsening, four entries per row)
    Elasticity e = MakeElasticity();
    SystemsBoomerAMG amg(3, true);
    amg.SetPrintLevel(0);
    amg.SetPeriodicCoarsening();
    amg.SetOperator(*e.K);
    auto* data = static_cast<hypre_ParAMGData*>(static_cast<void*>(static_cast<HYPRE_Solver>(amg)));
    if (mfem::HypreUsingGPU()) {
        EXPECT_EQ(hypre_ParAMGDataAggNumLevels(data), 0);
        EXPECT_EQ(hypre_ParAMGDataPMaxElmts(data), 4);
    } else {
        EXPECT_EQ(hypre_ParAMGDataAggNumLevels(data), SystemsBoomerAMG::PERIODIC_AGGRESSIVE_LEVELS);
        EXPECT_EQ(hypre_ParAMGDataPMaxElmts(data), SystemsBoomerAMG::PERIODIC_MAX_INTERP_ELEMENTS);
    }
    EXPECT_DOUBLE_EQ(hypre_ParAMGDataStrongThreshold(data),
                     SystemsBoomerAMG::PERIODIC_STRONG_THRESHOLD);
    EXPECT_GT(CgIterations(*e.K, amg), 0);
}

TEST(SystemsAmg, SameIterationsAsOptionsAfterTheOperator) {
    // The reference is plain HypreBoomerAMG with the systems options set after its operator, the
    // order in which every MFEM version builds the map. (With an MFEM that keeps the map across
    // operators, setting the options first is equivalent too; with one that does not, only
    // SystemsBoomerAMG is.)
    Elasticity e = MakeElasticity();
    SystemsBoomerAMG systems(3, true);
    systems.SetPrintLevel(0);
    mfem::HypreBoomerAMG after(*e.K);
    after.SetPrintLevel(0);
    after.SetSystemsOptions(3, true);
    const int it_systems = CgIterations(*e.K, systems);
    const int it_after = CgIterations(*e.K, after);
    if (mfem::Mpi::Root()) {
        std::cout << "  CG iterations: SystemsBoomerAMG " << it_systems
                  << ", options after the operator " << it_after << "\n";
    }
    EXPECT_EQ(it_systems, it_after);
}

} // namespace
