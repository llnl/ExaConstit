/**
 * @file test_rigid_mode_correction.cpp
 * @brief Checks the rigid-mode coarse correction (rigid_mode_correction.hpp, theory manual §14.8)
 *
 * A linear elastic cube (4^3 hexahedra, serial, MPI_COMM_SELF) held only at three points, like a
 * periodic box at its corners: its rigid body modes are near-null modes. With B = Jacobi:
 * - the balanced preconditioner M is symmetric;
 * - M is exact on the span of the modes: M (A t) = t;
 * - CG with M needs far fewer iterations than with B, to the same solution;
 * - the iteration count and the number of kept modes do not depend on the length unit or on the
 *   DOF ordering.
 */
#include <cmath>

#include "periodic_bcs/rigid_mode_correction.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::RigidModeCorrection;

struct PinnedCube {
    std::unique_ptr<mfem::Mesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::FiniteElementSpace> fes;
    std::unique_ptr<mfem::BilinearForm> form;
    mfem::SparseMatrix A;
    mfem::Vector coords, select, diag;
};

/// Elastic cube of size `unit`, pinned at the origin (all components), at (unit, 0, 0) in y and z,
/// and at (0, unit, 0) in z: just enough to remove the rigid motions
PinnedCube MakeCube(double unit, mfem::Ordering::Type ordering) {
    PinnedCube s;
    s.mesh = std::make_unique<mfem::Mesh>(
        mfem::Mesh::MakeCartesian3D(4, 4, 4, mfem::Element::HEXAHEDRON, unit, unit, unit));
    s.fec = std::make_unique<mfem::H1_FECollection>(1, 3);
    s.fes = std::make_unique<mfem::FiniteElementSpace>(s.mesh.get(), s.fec.get(), 3, ordering);
    // Heterogeneous stiffness, in units that scale with the length like a real tangent
    mfem::FunctionCoefficient lambda([&](const mfem::Vector& x) {
        return (x(0) < 0.5 * unit ? 1.0 : 10.0) / unit;
    });
    mfem::FunctionCoefficient mu([&](const mfem::Vector& x) {
        return (x(1) < 0.5 * unit ? 1.0 : 5.0) / unit;
    });
    s.form = std::make_unique<mfem::BilinearForm>(s.fes.get());
    s.form->AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
    s.form->Assemble();
    s.form->Finalize();

    mfem::GridFunction X(s.fes.get());
    s.mesh->SetNodalFESpace(s.fes.get());
    s.mesh->GetNodes(X);
    s.coords = X;
    mfem::Array<int> ess;
    const int nv = s.fes->GetNDofs();
    for (int v = 0; v < nv; v++) {
        double p[3];
        for (int c = 0; c < 3; c++) {
            p[c] = X(s.fes->DofToVDof(v, c));
        }
        const bool origin = std::abs(p[0]) + std::abs(p[1]) + std::abs(p[2]) < 1e-12 * unit;
        const bool x_end = std::abs(p[0] - unit) + std::abs(p[1]) + std::abs(p[2]) < 1e-12 * unit;
        const bool y_end = std::abs(p[0]) + std::abs(p[1] - unit) + std::abs(p[2]) < 1e-12 * unit;
        for (int c = 0; c < 3; c++) {
            if (origin || (x_end && c > 0) || (y_end && c == 2)) {
                ess.Append(s.fes->DofToVDof(v, c));
            }
        }
    }
    s.A = s.form->SpMat();
    for (int e : ess) {
        s.A.EliminateRowCol(e, mfem::Operator::DIAG_ONE);
    }
    s.select.SetSize(s.A.Height());
    s.select = 1.0;
    for (int e : ess) {
        s.select(e) = 0.0;
    }
    s.A.GetDiag(s.diag);
    return s;
}

/// y = D^-1 x
class Jacobi : public mfem::Solver {
public:
    explicit Jacobi(const mfem::Vector& d) : mfem::Solver(d.Size()), m_d(d) {}
    void SetOperator(const mfem::Operator&) override {}
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        y.SetSize(x.Size());
        for (int i = 0; i < x.Size(); i++) {
            y(i) = x(i) / m_d(i);
        }
    }

private:
    const mfem::Vector& m_d;
};

struct CgResult {
    int iterations;
    mfem::Vector x;
};

CgResult SolveCg(const mfem::SparseMatrix& A, mfem::Solver& prec, const mfem::Vector& b) {
    mfem::CGSolver cg(MPI_COMM_SELF);
    cg.SetRelTol(1e-10);
    cg.SetAbsTol(0.0);
    cg.SetMaxIter(5000);
    cg.SetPreconditioner(prec);
    cg.SetOperator(A);
    CgResult r;
    r.x.SetSize(b.Size());
    r.x = 0.0;
    cg.Mult(b, r.x);
    EXPECT_TRUE(cg.GetConverged());
    r.iterations = cg.GetNumIterations();
    return r;
}

/// A smooth body-force-like right-hand side (zero on the pinned DOFs)
mfem::Vector RightHandSide(const PinnedCube& s) {
    mfem::Vector b(s.A.Height());
    for (int i = 0; i < b.Size(); i++) {
        b(i) = s.select(i) * std::sin(1.0 + 0.37 * i);
    }
    return b;
}

TEST(RigidModeCorrection, SymmetricAndExactOnTheModes) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    auto modes = RigidModeCorrection::RigidBodyModes(s.coords, s.select, false, MPI_COMM_SELF);
    const std::vector<mfem::Vector> modes_copy = modes;
    Jacobi jacobi(s.diag);
    RigidModeCorrection M(MPI_COMM_SELF, std::move(modes));
    M.SetPreconditioner(jacobi);
    M.SetOperator(s.A);
    EXPECT_EQ(M.NumKeptModes(), 6);

    // Symmetry: x . M y = y . M x
    mfem::Vector x(s.A.Height()), y(s.A.Height()), Mx(s.A.Height()), My(s.A.Height());
    for (int i = 0; i < x.Size(); i++) {
        x(i) = std::cos(0.3 * i);
        y(i) = std::sin(0.7 * i + 0.2);
    }
    M.Mult(x, Mx);
    M.Mult(y, My);
    EXPECT_NEAR(x * My, y * Mx, 1e-12 * std::abs(x * My));

    // Exact on the span: M (A t) = t
    for (const mfem::Vector& t : modes_copy) {
        mfem::Vector At(t.Size()), MAt(t.Size());
        s.A.Mult(t, At);
        M.Mult(At, MAt);
        MAt -= t;
        EXPECT_LT(MAt.Normlinf(), 1e-10 * t.Normlinf());
    }
}

TEST(RigidModeCorrection, CutsIterationsWithoutChangingTheSolution) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    const mfem::Vector b = RightHandSide(s);
    Jacobi jacobi(s.diag);
    const CgResult plain = SolveCg(s.A, jacobi, b);
    RigidModeCorrection M(
        MPI_COMM_SELF,
        RigidModeCorrection::RigidBodyModes(s.coords, s.select, false, MPI_COMM_SELF));
    M.SetPreconditioner(jacobi);
    const CgResult corrected = SolveCg(s.A, M, b);
    std::cout << "  CG iterations, Jacobi " << plain.iterations << ", with the rigid modes "
              << corrected.iterations << "\n";
    EXPECT_LT(corrected.iterations, 0.7 * plain.iterations);
    mfem::Vector diff(plain.x);
    diff -= corrected.x;
    EXPECT_LT(diff.Normlinf(), 1e-7 * plain.x.Normlinf());
}

TEST(RigidModeCorrection, LengthUnitAndOrderingDoNotMatter) {
    int reference = -1;
    for (const auto ordering : {mfem::Ordering::byNODES, mfem::Ordering::byVDIM}) {
        for (const double unit : {1e-6, 1.0, 1e6}) {
            PinnedCube s = MakeCube(unit, ordering);
            const mfem::Vector b = RightHandSide(s);
            Jacobi jacobi(s.diag);
            RigidModeCorrection M(
                MPI_COMM_SELF,
                RigidModeCorrection::RigidBodyModes(
                    s.coords, s.select, ordering == mfem::Ordering::byVDIM, MPI_COMM_SELF));
            M.SetPreconditioner(jacobi);
            const CgResult r = SolveCg(s.A, M, b);
            EXPECT_EQ(M.NumKeptModes(), 6) << "unit " << unit;
            if (reference < 0) {
                reference = r.iterations;
            }
            // Same problem up to scaling and a permutation: the iteration count may differ only
            // by round-off effects
            EXPECT_NEAR(r.iterations, reference, 2) << "unit " << unit << " ordering " << ordering;
        }
    }
}

} // namespace
