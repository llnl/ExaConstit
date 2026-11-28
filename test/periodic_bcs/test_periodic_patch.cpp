/**
 * @file test_periodic_patch.cpp
 * @brief Patch tests of the periodic saddle-point system on linear elasticity
 *
 * The whole periodic machinery (PeriodicConstraints, ConstrainedMechOperator,
 * SaddlePointPreconditioner) solves a linear-elastic RVE under a prescribed macroscopic
 * deformation gradient F_bar, with MFEM's elasticity integrator in place of ExaConstit's material
 * models, so that the constraint code is tested on its own. Total-primal convention (theory manual
 * §5.2): the unknown is the total displacement u, the corners are pinned to the affine field
 * u_lin = (F_bar - I) X, and the constraint is C u = g with g = C u_lin. One Newton step with a
 * tight GMRES solve gives the solution of this linear problem.
 *
 * Cases, the same as the old prototype's patch tests (4^3 unit cube, E = 70e3 / 350e3, nu = 0.3):
 * - homogeneous (F_bar "mild"): the affine field is the exact solution, so the fluctuation
 *   u - u_lin must vanish to solver precision (§1.5 patch test);
 * - strip (x < 1/2 soft) and checkerboard (octant XOR), F_bar = diag(1.2, 0.95, 0.95): a real
 *   fluctuation, compared with the old branch's ||u - u_lin||_inf (its tests' recorded values);
 * - the same with the y = 1 face perturbed in plane (x += 0.05 sin(pi x)), so the y faces and the
 *   x-direction edges on them do not match.
 * Every case also checks the average theorem <F> = F_bar (§15.1) and the constraint residual
 * C u - g, and runs on hex and tet meshes of order 1 and 2 (the old values only exist for hex
 * order 1).
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='*PeriodicPatch*'
 */
#include "mfem.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/periodic_amgf.hpp"
#include "periodic_bcs/periodic_constraints.hpp"
#include "periodic_bcs/periodic_warm_start.hpp"
#include "periodic_bcs/periodicity_mask.hpp"
#include "periodic_bcs/saddle_point_preconditioner.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

enum class Pattern { HOMOGENEOUS, STRIP, CHECKERBOARD };

/// Linear elasticity as a "nonlinear" operator: Mult(u) = K u with the essential rows zeroed,
/// GetGradient() = K with the essential rows and columns eliminated
class LinearElasticOperator : public mfem::Operator {
public:
    LinearElasticOperator(mfem::HypreParMatrix& K, const mfem::Array<int>& ess_tdofs)
        : mfem::Operator(K.Height()), m_K(K), m_ess(ess_tdofs), m_K_e(new mfem::HypreParMatrix(K)) {
        delete m_K_e->EliminateRowsCols(m_ess);
    }
    void Mult(const mfem::Vector& u, mfem::Vector& y) const override {
        m_K.Mult(u, y);
        y.SetSubVector(m_ess, 0.0);
    }
    mfem::Operator& GetGradient(const mfem::Vector&) const override {
        return *m_K_e;
    }

private:
    mfem::HypreParMatrix& m_K;
    mfem::Array<int> m_ess;
    std::unique_ptr<mfem::HypreParMatrix> m_K_e;
};

/// Mesh variations of the patch RVE
struct MeshVariant {
    /// x -> x^(1 + 0.6 y): element sizes vary ~3x along x, differently on the faces y = 0 and
    /// y = 1 (non-matching, graded); the box stays [0, L]^3
    bool graded = false;
    /// Box edge length (the length unit must not matter)
    double length = 1.0;
    /// AMGF (periodic_amgf.hpp) instead of AMG on the velocity block, with the augmented
    /// (gamma = 3) block-triangular preconditioner
    bool amgf = false;
};

struct PatchResult {
    double fluctuation;     ///< ||u - u_lin||_inf
    double average_F_error; ///< ||<F> - F_bar||_inf
    double constraint_res;  ///< ||C u - g||_inf
};

PatchResult RunPatch(mfem::Element::Type type,
                     int order,
                     Pattern pattern,
                     bool perturb,
                     const PeriodicityMask& mask = PeriodicityMask::Full(),
                     int* num_rotation_pins = nullptr,
                     const MeshVariant& variant = MeshVariant()) {
    const int n = 4;
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(n, n, n, type, 1.0, 1.0, 1.0, false);
    for (int e = 0; e < serial.GetNE(); e++) {
        mfem::Vector c;
        serial.GetElementCenter(e, c);
        int attr = 1;
        if (pattern == Pattern::STRIP) {
            attr = c(0) < 0.5 ? 1 : 2;
        } else if (pattern == Pattern::CHECKERBOARD) {
            const int count = (c(0) > 0.5) + (c(1) > 0.5) + (c(2) > 0.5);
            attr = (count % 2 == 0) ? 1 : 2;
        }
        serial.SetAttribute(e, attr);
    }
    serial.SetAttributes();
    if (perturb) {
        for (int v = 0; v < serial.GetNV(); v++) {
            double* x = serial.GetVertex(v);
            if (std::abs(x[1] - 1.0) < 1e-12) {
                x[0] += 0.05 * std::sin(M_PI * x[0]);
            }
        }
    }
    for (int v = 0; v < serial.GetNV(); v++) {
        double* x = serial.GetVertex(v);
        if (variant.graded) {
            x[0] = std::pow(x[0], 1.0 + 0.6 * x[1]);
        }
        for (int d = 0; d < 3; d++) {
            x[d] *= variant.length;
        }
    }
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    mesh.SetCurvature(order, false, 3, mfem::Ordering::byNODES);
    mfem::H1_FECollection fec(order, 3);
    mfem::ParFiniteElementSpace fes(&mesh, &fec, 3, mfem::Ordering::byNODES);
    mfem::ParGridFunction X(&fes);
    mesh.GetNodes(X);

    // Material: E per attribute, nu = 0.3
    const double nu = 0.3;
    mfem::Vector lambda_v(2), mu_v(2);
    const double E[2] = {70.0e3, pattern == Pattern::HOMOGENEOUS ? 70.0e3 : 350.0e3};
    for (int a = 0; a < 2; a++) {
        lambda_v(a) = E[a] * nu / ((1 + nu) * (1 - 2 * nu));
        mu_v(a) = E[a] / (2 * (1 + nu));
    }
    mfem::PWConstCoefficient lambda(lambda_v), mu(mu_v);
    mfem::ParBilinearForm a(&fes);
    a.AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
    a.Assemble();
    a.Finalize();
    std::unique_ptr<mfem::HypreParMatrix> K(a.ParallelAssemble());

    // Macroscopic deformation gradient
    double F[3][3] = {{1.2, 0.0, 0.0}, {0.0, 0.95, 0.0}, {0.0, 0.0, 0.95}};
    if (pattern == Pattern::HOMOGENEOUS) {
        const double mild[3][3] = {{1.05, 0.02, 0.01}, {0.01, 0.97, 0.02}, {0.02, 0.01, 1.03}};
        std::copy(&mild[0][0], &mild[0][0] + 9, &F[0][0]);
    }
    mfem::DenseMatrix F_minus_I(3);
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
            F_minus_I(i, k) = F[i][k] - (i == k ? 1.0 : 0.0);
        }
    }
    mfem::VectorFunctionCoefficient affine(3, [&](const mfem::Vector& x, mfem::Vector& u) {
        for (int i = 0; i < 3; i++) {
            u(i) = F_minus_I(i, 0) * x(0) + F_minus_I(i, 1) * x(1) + F_minus_I(i, 2) * x(2);
        }
    });
    mfem::ParGridFunction u_lin_gf(&fes);
    u_lin_gf.ProjectCoefficient(affine);
    mfem::Vector u_lin(fes.GetTrueVSize());
    u_lin_gf.GetTrueDofs(u_lin);

    PeriodicConstraints constraints(fes, X, mask);
    if (num_rotation_pins != nullptr) {
        *num_rotation_pins = constraints.NumRotationPins();
    }
    LinearElasticOperator elastic(*K, constraints.GetCornerTrueDofs());
    ConstrainedMechOperator op(elastic, constraints);
    mfem::Vector g;
    constraints.RightHandSide(F_minus_I, g);
    op.SetConstraintRightHandSide(g);

    std::shared_ptr<mfem::Solver> tangent;
    bool upper_triangular = false;
    double gamma = 0.0;
    if (variant.amgf) {
#if defined(MFEM_USE_SUPERLU)
        tangent = std::make_shared<PeriodicAMGF>(constraints, 3, true, 0);
        upper_triangular = true;
        gamma = SaddlePointPreconditioner::DEFAULT_GAMMA;
#endif
    } else {
        auto amg = std::make_shared<mfem::HypreBoomerAMG>();
        amg->SetSystemsOptions(3, true);
        amg->SetPrintLevel(0);
        tangent = amg;
    }
    SaddlePointPreconditioner prec(constraints, tangent, upper_triangular, gamma);
    mfem::GMRESSolver gmres(MPI_COMM_WORLD);
    // Relative tolerances only: an absolute one would depend on the length unit of the mesh
    gmres.SetRelTol(1e-13);
    gmres.SetAbsTol(0.0);
    gmres.SetMaxIter(3000);
    gmres.SetKDim(200);
    gmres.SetPreconditioner(prec);
    mfem::NewtonSolver newton(MPI_COMM_WORLD);
    newton.SetSolver(gmres);
    newton.SetOperator(op);
    newton.SetRelTol(1e-12);
    newton.SetAbsTol(0.0);
    newton.SetMaxIter(3);
    newton.iterative_mode = true;
    if (std::getenv("PERIODIC_PATCH_VERBOSE")) {
        gmres.SetPrintLevel(mfem::IterativeSolver::PrintLevel().Summary());
        newton.SetPrintLevel(mfem::IterativeSolver::PrintLevel().Iterations());
    }

    // Start: corners at the affine values, everything else zero, multipliers zero
    // (host writes through HostReadWrite: the tests also run on MFEM's debug device)
    mfem::Vector x(op.GetBlockOffsets()[2]);
    x.UseDevice(true);
    x = 0.0;
    {
        double* xh = x.HostReadWrite(); // the velocity block starts at offset 0
        const double* uh = u_lin.HostRead();
        for (int t : constraints.GetCornerTrueDofs()) {
            xh[t] = uh[t];
        }
    }
    mfem::Vector zero;
    newton.Mult(zero, x);
    EXPECT_TRUE(newton.GetConverged());

    PatchResult result;
    mfem::Vector u(op.GetBlockOffsets()[1]);
    u.UseDevice(true);
    exaconstit::periodic::CopyFromBlock(x, 0, u);
    mfem::Vector Cu(constraints.NumRows());
    constraints.Mult(u, Cu);
    Cu -= g;
    result.constraint_res = mfem::GlobalLpNorm(mfem::infinity(), Cu.Normlinf(), MPI_COMM_WORLD);
    mfem::Vector du(u);
    du -= u_lin;
    result.fluctuation = mfem::GlobalLpNorm(mfem::infinity(), du.Normlinf(), MPI_COMM_WORLD);

    // <F> = I + (1/V) int grad u dV
    mfem::ParGridFunction u_gf(&fes);
    u_gf.SetFromTrueDofs(u);
    double integral[10] = {}; // 9 gradient entries and the volume
    mfem::DenseMatrix grad;
    for (int e = 0; e < mesh.GetNE(); e++) {
        mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
        const mfem::IntegrationRule& ir = mfem::IntRules.Get(mesh.GetElementGeometry(e),
                                                             2 * order + 2);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            T->SetIntPoint(&ir.IntPoint(q));
            u_gf.GetVectorGradient(*T, grad);
            const double w = ir.IntPoint(q).weight * T->Weight();
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    integral[3 * i + j] += w * grad(i, j);
                }
            }
            integral[9] += w;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, integral, 10, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    result.average_F_error = 0.0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            const double avg_F = (i == j ? 1.0 : 0.0) + integral[3 * i + j] / integral[9];
            result.average_F_error = std::max(result.average_F_error, std::abs(avg_F - F[i][j]));
        }
    }
    return result;
}

/// The old prototype's ||u - u_lin||_inf (hex, order 1, its patch tests at 2 ranks)
double OldFluctuation(Pattern pattern, bool perturb) {
    if (pattern == Pattern::STRIP) {
        return perturb ? 0.0518647 : 0.052381;
    }
    if (pattern == Pattern::CHECKERBOARD) {
        return perturb ? 0.0438037 : 0.0432665;
    }
    return 0.0;
}

class PeriodicPatchTest
    : public ::testing::TestWithParam<std::tuple<mfem::Element::Type, int, Pattern, bool>> {};

TEST_P(PeriodicPatchTest, SolvesTheRve) {
    const auto [type, order, pattern, perturb] = GetParam();
    const PatchResult r = RunPatch(type, order, pattern, perturb);
    if (mfem::Mpi::Root()) {
        std::cout << "  ||u - u_lin||_inf = " << r.fluctuation
                  << ", ||<F> - F_bar||_inf = " << r.average_F_error
                  << ", ||C u - g||_inf = " << r.constraint_res << "\n";
    }
    EXPECT_LT(r.constraint_res, 1e-9);
    if (order >= 2 && perturb) {
        // KNOWN LIMITATION (to be fixed in phase 8, see AUDIT_LOG 2026-11-27): with order >= 2 the
        // constraint uses the linear shapes of the refined (LOR) boundary elements for the velocity
        // too, which differ from the order-p trace between the nodes. On matching faces the two
        // sides' errors mirror each other and cancel; on non-matching faces they do not, so the
        // patch test is only approximate. Reported here, checked loosely.
        if (mfem::Mpi::Root()) {
            std::cout << "  (order >= 2 on non-matching faces: known LOR limitation, phase 8)\n";
        }
        EXPECT_LT(r.average_F_error, 1e-3);
        return;
    }
    EXPECT_LT(r.average_F_error, 1e-9);
    if (pattern == Pattern::HOMOGENEOUS) {
        EXPECT_LT(r.fluctuation, 1e-9) << "homogeneous RVE: the affine field is the solution";
    } else {
        EXPECT_GT(r.fluctuation, 1e-3);
        if (type == mfem::Element::HEXAHEDRON && order == 1) {
            // Matching faces: the same discrete problem as the old prototype. Non-matching: the old
            // code used reference-element quad duals, exact only on parallelograms, so the answers
            // differ slightly.
            const double old = OldFluctuation(pattern, perturb);
            EXPECT_NEAR(r.fluctuation, old, perturb ? 2e-2 * old : 1e-5 * old);
        }
    }
}

TEST(PeriodicPatchRotation, SingleComponentMaskIsSolvable) {
    // Only v_x periodic (on every face pair), nothing else on v_y and v_z: without the extra
    // corner pin (theory manual §12.3) a rigid rotation about x would make the saddle-point
    // system singular. With it, Newton must converge in one step on this linear problem, the
    // constraint must hold, and the answer must be the same on every rank count.
    PeriodicityMask x_component;
    x_component.face_pair = {{{true, false, false}, {true, false, false}, {true, false, false}}};
    int pins = -1;
    const PatchResult r = RunPatch(
        mfem::Element::HEXAHEDRON, 1, Pattern::CHECKERBOARD, false, x_component, &pins);
    EXPECT_EQ(pins, 1);
    EXPECT_LT(r.constraint_res, 1e-9);
    EXPECT_TRUE(std::isfinite(r.fluctuation));
    if (mfem::Mpi::Root()) {
        std::cout << "  x-only: ||u - u_lin||_inf = " << r.fluctuation << "\n";
    }
}

TEST(PeriodicPatchPreconditioner, DefiningIdentities) {
    // The preconditioner's factors against an independent assembly of K_gamma and S_hat, with an
    // exact inner solve (tight CG) so only the block algebra is tested (saddle_point_preconditioner
    // .hpp). Block-triangular (GMRES): K_gamma y_v + C^T y_l = x_v + gamma C^T S^-1 x_l and
    // y_l = -(1 + gamma) S^-1 x_l. Block-diagonal (MINRES): K_gamma y_v = x_v, y_l = gamma S^-1
    // x_l.
    const int n = 3;
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
        n, n, n, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0, false);
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    mesh.SetCurvature(1, false, 3, mfem::Ordering::byNODES);
    mfem::H1_FECollection fec(1, 3);
    mfem::ParFiniteElementSpace fes(&mesh, &fec, 3, mfem::Ordering::byNODES);
    mfem::ParGridFunction X(&fes);
    mesh.GetNodes(X);
    mfem::ConstantCoefficient lambda(4.0e4), mu(2.7e4);
    mfem::ParBilinearForm a(&fes);
    a.AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
    a.Assemble();
    a.Finalize();
    std::unique_ptr<mfem::HypreParMatrix> K(a.ParallelAssemble());

    PeriodicConstraints constraints(fes, X);
    LinearElasticOperator elastic(*K, constraints.GetCornerTrueDofs());
    ConstrainedMechOperator op(elastic, constraints);
    const int num_v = fes.GetTrueVSize(), num_l = constraints.NumRows();
    mfem::Vector state(num_v + num_l), state_v(num_v);
    state = 0.0;
    state_v = 0.0;
    mfem::Operator& J = op.GetGradient(state);
    auto& K_e = dynamic_cast<mfem::HypreParMatrix&>(elastic.GetGradient(state_v));
    auto GlobalMax = [](double v) {
        MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return v;
    };
    mfem::HypreParMatrix& C_e = constraints.GetJacobianBlock();

    // Independent S_hat and K_gamma
    const double gamma = 3.0;
    mfem::Vector d(num_v), inv_s(num_l);
    K_e.GetDiag(d);
    {
        double* d_h = d.HostReadWrite();
        for (int j = 0; j < num_v; j++) {
            d_h[j] = 1.0 / d_h[j];
        }
    }
    // S_ii = sum_j C_ij^2 / K_jj = (C D C^T)_ii with D = diag(1/K_jj)
    std::unique_ptr<mfem::HypreParMatrix> Ct(C_e.Transpose());
    mfem::HypreParMatrix CtD(*Ct);
    CtD.ScaleRows(d);
    std::unique_ptr<mfem::HypreParMatrix> S(mfem::ParMult(&C_e, &CtD, true));
    S->GetDiag(inv_s);
    {
        double* s_h = inv_s.HostReadWrite();
        for (int i = 0; i < num_l; i++) {
            s_h[i] = 1.0 / s_h[i];
        }
    }
    mfem::HypreParMatrix CS(C_e);
    CS.ScaleRows(inv_s);
    std::unique_ptr<mfem::HypreParMatrix> CtSC(mfem::ParMult(Ct.get(), &CS, true));
    std::unique_ptr<mfem::HypreParMatrix> K_gamma(mfem::Add(1.0, K_e, gamma, *CtSC));

    for (bool triangular : {true, false}) {
        auto amg = std::make_shared<mfem::HypreBoomerAMG>();
        amg->SetSystemsOptions(3, true);
        amg->SetPrintLevel(0);
        auto exact = std::make_shared<mfem::CGSolver>(MPI_COMM_WORLD);
        exact->SetRelTol(1e-14);
        exact->SetAbsTol(0.0);
        exact->SetMaxIter(2000);
        exact->SetPreconditioner(*amg);
        SaddlePointPreconditioner prec(constraints, exact, triangular, gamma);
        prec.SetOperator(J);
        ASSERT_EQ(prec.GetActiveGamma(), gamma);

        mfem::Vector x(num_v + num_l), y(num_v + num_l);
        x.Randomize(17);
        y = 0.0;
        prec.Mult(x, y);
        mfem::Vector x_v(num_v), x_l(num_l), y_v(num_v), y_l(num_l);
        exaconstit::periodic::CopyFromBlock(x, 0, x_v);
        exaconstit::periodic::CopyFromBlock(x, num_v, x_l);
        exaconstit::periodic::CopyFromBlock(y, 0, y_v);
        exaconstit::periodic::CopyFromBlock(y, num_v, y_l);
        mfem::Vector w(num_l); // S^-1 x_l
        {
            const double* s_h = inv_s.HostRead();
            const double* x_h = x_l.HostRead();
            double* w_h = w.HostWrite();
            for (int i = 0; i < num_l; i++) {
                w_h[i] = s_h[i] * x_h[i];
            }
        }
        // Multiplier block
        mfem::Vector expect_l(w);
        expect_l *= triangular ? -(1.0 + gamma) : gamma;
        expect_l -= y_l;
        EXPECT_LT(GlobalMax(expect_l.Normlinf()), 1e-12 * GlobalMax(y_l.Normlinf()))
            << (triangular ? "triangular" : "diagonal") << ": multiplier block";
        // Velocity block
        mfem::Vector lhs(num_v), rhs(x_v);
        K_gamma->Mult(y_v, lhs);
        if (triangular) {
            C_e.MultTranspose(1.0, y_l, 1.0, lhs);
            C_e.MultTranspose(gamma, w, 1.0, rhs);
        }
        lhs -= rhs;
        EXPECT_LT(GlobalMax(lhs.Normlinf()), 1e-9 * GlobalMax(rhs.Normlinf()))
            << (triangular ? "triangular" : "diagonal") << ": velocity block";
    }
}

TEST(PeriodicPatchWarmStart, LinearStepIsExact) {
    // Theory manual (13.2c), periodic_warm_start.hpp: for a linear material the warm start from
    // (v = 0, any lambda) to new corner values is the exact solution of the step, so the full
    // residual [K v + C_e^T lambda; C v - g] must vanish once the corners take their values.
    const int n = 4;
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
        n, n, n, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0, false);
    for (int e = 0; e < serial.GetNE(); e++) {
        mfem::Vector c;
        serial.GetElementCenter(e, c);
        const int count = (c(0) > 0.5) + (c(1) > 0.5) + (c(2) > 0.5);
        serial.SetAttribute(e, (count % 2 == 0) ? 1 : 2);
    }
    serial.SetAttributes();
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    mesh.SetCurvature(1, false, 3, mfem::Ordering::byNODES);
    mfem::H1_FECollection fec(1, 3);
    mfem::ParFiniteElementSpace fes(&mesh, &fec, 3, mfem::Ordering::byNODES);
    mfem::ParGridFunction X(&fes);
    mesh.GetNodes(X);
    mfem::Vector lambda_v(2), mu_v(2);
    const double E[2] = {70.0e3, 350.0e3}, nu = 0.3;
    for (int a = 0; a < 2; a++) {
        lambda_v(a) = E[a] * nu / ((1 + nu) * (1 - 2 * nu));
        mu_v(a) = E[a] / (2 * (1 + nu));
    }
    mfem::PWConstCoefficient lam(lambda_v), mu(mu_v);
    mfem::ParBilinearForm form(&fes);
    form.AddDomainIntegrator(new mfem::ElasticityIntegrator(lam, mu));
    form.Assemble();
    form.Finalize();
    std::unique_ptr<mfem::HypreParMatrix> K(form.ParallelAssemble());

    mfem::DenseMatrix F_minus_I(3);
    F_minus_I = 0.0;
    F_minus_I(0, 0) = 0.2;
    F_minus_I(1, 1) = -0.05;
    F_minus_I(2, 2) = -0.05;
    F_minus_I(0, 1) = 0.03;
    mfem::VectorFunctionCoefficient affine(3, [&](const mfem::Vector& x, mfem::Vector& u) {
        F_minus_I.Mult(x, u);
    });
    mfem::ParGridFunction u_lin_gf(&fes);
    u_lin_gf.ProjectCoefficient(affine);
    mfem::Vector u_lin(fes.GetTrueVSize());
    u_lin_gf.GetTrueDofs(u_lin);

    PeriodicConstraints constraints(fes, X);
    LinearElasticOperator elastic(*K, constraints.GetCornerTrueDofs());
    ConstrainedMechOperator op(elastic, constraints);
    mfem::Vector g;
    constraints.RightHandSide(F_minus_I, g);
    op.SetConstraintRightHandSide(g);
    const int num_v = fes.GetTrueVSize(), num_l = constraints.NumRows();

    // deltaF: the new corner values (v_prev = 0); force = K_full deltaF, essential rows zeroed
    mfem::Vector delta_F(num_v), force(num_v);
    delta_F = 0.0;
    {
        double* d_h = delta_F.HostReadWrite();
        const double* u_h = u_lin.HostRead();
        for (int t : constraints.GetCornerTrueDofs()) {
            d_h[t] = u_h[t];
        }
    }
    K->Mult(delta_F, force);
    force.SetSubVector(constraints.GetCornerTrueDofs(), 0.0);

    auto amg = std::make_shared<mfem::HypreBoomerAMG>();
    amg->SetSystemsOptions(3, true);
    amg->SetPrintLevel(0);
    SaddlePointPreconditioner prec(constraints, amg, true);
    mfem::GMRESSolver gmres(MPI_COMM_WORLD);
    gmres.SetRelTol(1e-14);
    gmres.SetAbsTol(0.0);
    gmres.SetMaxIter(2000);
    gmres.SetKDim(200);
    gmres.SetPreconditioner(prec);
    mfem::Vector r0(num_v + num_l);
    {
        // residual at the start (v = deltaF, lambda = 0), the scale of the check
        mfem::Vector start(num_v + num_l);
        start = 0.0;
        exaconstit::periodic::CopyIntoBlock(start, 0, delta_F);
        op.Mult(start, r0);
    }
    // Start from arbitrary multipliers: the step is linear, so the result must not depend on
    // them, and the C_e^T lambda term of the force block is exercised
    mfem::Vector lambda(num_l), dv;
    lambda.Randomize(5);
    lambda *= 100.0;
    exaconstit::periodic::SolvePeriodicWarmStart(
        constraints,
        elastic.GetGradient(delta_F),
        force,
        delta_F,
        g,
        lambda,
        dv,
        [&](mfem::Operator& A, const mfem::Vector& rhs, mfem::Vector& sol) {
            gmres.SetOperator(A);
            gmres.Mult(rhs, sol);
        });
    ASSERT_TRUE(gmres.GetConverged());

    // v = v_prev - dv = -dv, then the corners take their new values
    mfem::Vector v(dv);
    v.Neg();
    {
        double* v_h = v.HostReadWrite();
        const double* u_h = u_lin.HostRead();
        for (int t : constraints.GetCornerTrueDofs()) {
            v_h[t] = u_h[t];
        }
    }
    mfem::Vector x(num_v + num_l), r(num_v + num_l);
    exaconstit::periodic::CopyIntoBlock(x, 0, v);
    exaconstit::periodic::CopyIntoBlock(x, num_v, lambda);
    op.Mult(x, r);
    const double r_norm = mfem::GlobalLpNorm(mfem::infinity(), r.Normlinf(), MPI_COMM_WORLD);
    const double r0_norm = mfem::GlobalLpNorm(mfem::infinity(), r0.Normlinf(), MPI_COMM_WORLD);
    if (mfem::Mpi::Root()) {
        std::cout << "  warm start: ||R|| " << r0_norm << " -> " << r_norm << "\n";
    }
    EXPECT_GT(r0_norm, 0.0);
    EXPECT_LT(r_norm, 1e-10 * r0_norm);
}

#if defined(MFEM_USE_SUPERLU)
TEST(PeriodicPatchAmgf, SolvesHeterogeneousRve) {
    // AMGF on the augmented velocity block (SuperLU_DIST on the constraint DOFs) must solve the
    // heterogeneous patch problems to the same answer as AMG, on any rank count
    for (const Pattern pattern : {Pattern::STRIP, Pattern::CHECKERBOARD}) {
        for (const bool perturb : {false, true}) {
            MeshVariant amgf;
            amgf.amgf = true;
            const PatchResult a = RunPatch(mfem::Element::HEXAHEDRON,
                                           1,
                                           pattern,
                                           perturb,
                                           PeriodicityMask::Full(),
                                           nullptr,
                                           amgf);
            const PatchResult b = RunPatch(mfem::Element::HEXAHEDRON, 1, pattern, perturb);
            EXPECT_LT(a.constraint_res, 1e-9);
            EXPECT_LT(a.average_F_error, 1e-9);
            EXPECT_NEAR(a.fluctuation, b.fluctuation, 1e-9 * b.fluctuation);
        }
    }
}
#endif

class PeriodicPatchMeshTest : public ::testing::TestWithParam<mfem::Element::Type> {};

TEST_P(PeriodicPatchMeshTest, GradedNonMatchingMesh) {
    // Element sizes graded ~3x along x and different on the two y faces: the homogeneous RVE must
    // still be reproduced exactly (the affine field solves it), with <F> = F_bar
    MeshVariant graded;
    graded.graded = true;
    const PatchResult r = RunPatch(
        GetParam(), 1, Pattern::HOMOGENEOUS, false, PeriodicityMask::Full(), nullptr, graded);
    EXPECT_LT(r.constraint_res, 1e-9);
    EXPECT_LT(r.average_F_error, 1e-9);
    EXPECT_LT(r.fluctuation, 1e-9);
    // Heterogeneous on the graded mesh: solvable, constraint satisfied
    const PatchResult h = RunPatch(
        GetParam(), 1, Pattern::CHECKERBOARD, false, PeriodicityMask::Full(), nullptr, graded);
    EXPECT_LT(h.constraint_res, 1e-9);
    EXPECT_LT(h.average_F_error, 1e-9);
}

TEST_P(PeriodicPatchMeshTest, LengthUnitDoesNotMatter) {
    // The same perturbed heterogeneous RVE in boxes of edge 1e-4, 1 and 1e4: the fluctuation
    // relative to the box size and the <F> error must not change
    std::array<PatchResult, 3> r;
    const std::array<double, 3> lengths = {1.0e-4, 1.0, 1.0e4};
    for (int k = 0; k < 3; k++) {
        MeshVariant v;
        v.length = lengths[k];
        r[k] = RunPatch(GetParam(), 1, Pattern::STRIP, true, PeriodicityMask::Full(), nullptr, v);
        // C u - g scales like L^3 (mortar weights ~ L^2, velocities ~ L)
        EXPECT_LT(r[k].constraint_res, 1e-9 * std::pow(lengths[k], 3));
        EXPECT_LT(r[k].average_F_error, 1e-9);
    }
    for (int k : {0, 2}) {
        EXPECT_NEAR(r[k].fluctuation / lengths[k], r[1].fluctuation, 1e-8 * r[1].fluctuation)
            << "box edge " << lengths[k];
    }
}

INSTANTIATE_TEST_SUITE_P(Meshes,
                         PeriodicPatchMeshTest,
                         ::testing::Values(mfem::Element::HEXAHEDRON, mfem::Element::TETRAHEDRON));

INSTANTIATE_TEST_SUITE_P(Cases,
                         PeriodicPatchTest,
                         ::testing::Combine(::testing::Values(mfem::Element::HEXAHEDRON,
                                                              mfem::Element::TETRAHEDRON),
                                            ::testing::Values(1, 2),
                                            ::testing::Values(Pattern::HOMOGENEOUS,
                                                              Pattern::STRIP,
                                                              Pattern::CHECKERBOARD),
                                            ::testing::Bool()));

} // namespace
