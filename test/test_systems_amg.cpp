/**
 * @file test_systems_amg.cpp
 * @brief SystemsBoomerAMG (src/solvers/systems_amg.hpp) keeps hypre's velocity component map
 *
 * MFEM's HypreBoomerAMG::SetSystemsOptions() builds the map from each DOF to its velocity
 * component from the operator's height at the time of the call, and SetOperator() resets the hypre
 * object. Called before the first SetOperator(), as ExaConstit did, hypre got no map and assumed
 * interleaved (byVDIM) components for a byNODES space. SystemsBoomerAMG re-applies the options at
 * every SetOperator(). The test checks the map hypre holds after two operators, and that AMG with
 * the map needs no more CG iterations than without it on an elasticity problem.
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
    const HYPRE_Int* map = hypre_IntArrayData(dof_func);
    ASSERT_NE(map, nullptr);
    for (int i = 0; i < n; i++) {
        ASSERT_EQ(map[i], i / nodes) << "DOF " << i << ": byNODES component expected";
    }
}

TEST(SystemsAmg, NoMoreIterationsThanWithoutTheMap) {
    Elasticity e = MakeElasticity();
    SystemsBoomerAMG with_map(3, true);
    with_map.SetPrintLevel(0);
    mfem::HypreBoomerAMG without_map; // the old ExaConstit setup: options before the operator
    without_map.SetSystemsOptions(3, true);
    without_map.SetPrintLevel(0);
    const int it_with = CgIterations(*e.K, with_map);
    const int it_without = CgIterations(*e.K, without_map);
    if (mfem::Mpi::Root()) {
        std::cout << "  CG iterations: AMG with the component map " << it_with << ", without "
                  << it_without << "\n";
    }
    EXPECT_LE(it_with, it_without);
}

} // namespace
