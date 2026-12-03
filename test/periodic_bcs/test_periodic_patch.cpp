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
 * The suite PeriodicScaling uses the same solves for the memory and communication per rank of
 * plan §7.4: ranks without a boundary vertex hold and send nothing in the constraint, and the
 * periodic objects' bytes per surface node and per velocity DOF stay under bounds that do not
 * depend on the mesh size or the number of ranks.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='*PeriodicPatch*'
 *     mpirun -np 4 exaconstit_tests --gtest_filter='PeriodicScaling.*'
 */
#include "solvers/systems_amg.hpp"
#include "solvers/trust_region_solver.hpp"

#include "mfem.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/condensed_mech_operator.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/periodic_amgf.hpp"
#include "periodic_bcs/periodic_condensation.hpp"
#include "periodic_bcs/periodic_constraints.hpp"
#include "periodic_bcs/periodic_warm_start.hpp"
#include "periodic_bcs/periodicity_mask.hpp"
#include "periodic_bcs/saddle_point_preconditioner.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

enum class Pattern { HOMOGENEOUS, STRIP, CHECKERBOARD };

/// K + S with S x = s_i x_{i+1} (a cyclic shift within the rank's rows, s_i a tenth of K's
/// diagonal): a non-symmetric operator with a known transpose, so that a transpose check can fail
class NonSymmetricOperator : public mfem::Operator {
public:
    explicit NonSymmetricOperator(const mfem::Operator& K) : mfem::Operator(K.Height()), m_K(K) {
        m_s.SetSize(height);
        m_s.UseDevice(true);
        K.AssembleDiagonal(m_s);
        m_s *= 0.1;
    }
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        m_K.Mult(x, y);
        const double* xh = x.HostRead();
        const double* sh = m_s.HostRead();
        double* yh = y.HostReadWrite();
        for (int i = 0; i < height; i++) {
            yh[i] += sh[i] * xh[(i + 1) % height];
        }
    }
    void MultTranspose(const mfem::Vector& x, mfem::Vector& y) const override {
        m_K.MultTranspose(x, y);
        const double* xh = x.HostRead();
        const double* sh = m_s.HostRead();
        double* yh = y.HostReadWrite();
        for (int i = 0; i < height; i++) {
            yh[(i + 1) % height] += sh[i] * xh[i];
        }
    }

private:
    const mfem::Operator& m_K;
    mfem::Vector m_s;
};

/// Linear elasticity as a "nonlinear" operator: Mult(u) = K u with the essential rows zeroed,
/// GetGradient() = K with the essential rows and columns eliminated
class LinearElasticOperator : public mfem::Operator {
public:
    /// A K_e that is not a HypreParMatrix, as with ExaConstit's EA / PA assembly
    class MatrixFree : public mfem::Operator {
    public:
        explicit MatrixFree(const mfem::HypreParMatrix& K) : mfem::Operator(K.Height()), m_K(K) {}
        void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
            m_K.Mult(x, y);
        }
        void MultTranspose(const mfem::Vector& x, mfem::Vector& y) const override {
            m_K.MultTranspose(x, y);
        }
        void AssembleDiagonal(mfem::Vector& diag) const override {
            m_K.AssembleDiagonal(diag);
        }

    private:
        const mfem::HypreParMatrix& m_K;
    };

    LinearElasticOperator(mfem::HypreParMatrix& K,
                          const mfem::Array<int>& ess_tdofs,
                          bool matrix_free = false)
        : mfem::Operator(K.Height()), m_K(K), m_ess(ess_tdofs), m_K_e(new mfem::HypreParMatrix(K)),
          m_matrix_free(matrix_free), m_K_e_free(*m_K_e) {
        delete m_K_e->EliminateRowsCols(m_ess);
    }
    void Mult(const mfem::Vector& u, mfem::Vector& y) const override {
        m_K.Mult(u, y);
        y.SetSubVector(m_ess, 0.0);
    }
    mfem::Operator& GetGradient(const mfem::Vector&) const override {
        if (m_matrix_free) {
            return m_K_e_free;
        }
        return *m_K_e;
    }

    /// The 3x3 node blocks of K_e in MechOperatorJacobiSmoother::SetupBlocks() layout:
    /// vector s holds K_e[(n,c), (n,c+s)] at (n,c), read from the local (diag) part of K_e
    const mfem::Vector& NodeBlocks(bool by_vdim = false) const {
        const int n = m_K_e->Height();
        m_node_blocks.SetSize(3 * n);
        m_node_blocks.UseDevice(true);
        double* t = m_node_blocks.HostWrite();
        m_K_e->HostRead();
        hypre_ParCSRMatrix* h = *m_K_e;
        const hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(h);
        for (int i = 0; i < n; i++) {
            for (int shift = 0; shift < 3; shift++) {
                const int j = ShiftedComponentIndex(i, n, by_vdim, shift);
                double value = 0.0;
                for (HYPRE_Int k = hypre_CSRMatrixI(diag)[i]; k < hypre_CSRMatrixI(diag)[i + 1];
                     k++) {
                    if (hypre_CSRMatrixJ(diag)[k] == j) {
                        value += hypre_CSRMatrixData(diag)[k];
                    }
                }
                t[shift * n + i] = value;
            }
        }
        return m_node_blocks;
    }

private:
    mfem::HypreParMatrix& m_K;
    mfem::Array<int> m_ess;
    std::unique_ptr<mfem::HypreParMatrix> m_K_e;
    bool m_matrix_free;
    mutable MatrixFree m_K_e_free;
    mutable mfem::Vector m_node_blocks;
};

/// Mesh variations of the patch RVE
struct MeshVariant {
    /// x -> x^(1 + 0.6 y): element sizes vary ~3x along x, differently on the faces y = 0 and
    /// y = 1 (non-matching, graded); the box stays [0, L]^3
    bool graded = false;
    /// Box edge length (the length unit must not matter)
    double length = 1.0;
    /// How the Newton step is solved
    enum class Solve {
        AMG,              ///< GMRES on the saddle point, AMG on the velocity block (gamma = 0)
        AMGF,             ///< GMRES, AMGF on the augmented (gamma = 3) velocity block
        CONDENSED_AMG,    ///< CG on the condensed system (§14.7), AMG on the assembled matrix
        CONDENSED_JACOBI, ///< CG on the condensed system, matrix-free K_e, Jacobi (EA / PA path)
        CONDENSED_BLOCK_JACOBI, ///< the same with 3x3 node-block Jacobi
        CONDENSED_GMRES,        ///< GMRES on the condensed system, AMG
        CONDENSED_MINRES,       ///< MINRES on the condensed system, AMG
    };
    Solve solve = Solve::AMG;
    /// AMG: the augmented (gamma = 3) block-triangular preconditioner, as AMGF uses
    bool augmented = false;
    /// Elements per box edge
    int cells = 4;
    /// Homogeneous RVE: the macroscopic F (row-major, 9 entries) in place of the default one
    std::vector<double> F_bar;
    /// More than one rank: rank 1 gets only the elements without a boundary vertex (its local
    /// AMGF subspace is empty), rank 0 the rest
    bool interior_rank = false;
    /// Velocity ordering
    mfem::Ordering::Type ordering = mfem::Ordering::byNODES;
    /// Relative tolerance of the linear solves
    double linear_rel_tol = 1e-13;
    /// Newton iterations (a linear problem needs one with tight linear solves)
    int newton_iterations = 3;
    /// Condensed solves only: ExaConstit's trust-region dogleg solver on the condensed residual
    /// (CondensedMechOperator, theory manual §14.9) instead of MFEM's Newton solver
    bool trust_region = false;
    /// Trust region: initial radius (in velocity units; ExaConstit's default otherwise)
    double trust_radius = 0.0;
};

struct PatchResult {
    double fluctuation;             ///< ||u - u_lin||_inf
    double average_F_error;         ///< ||<F> - F_bar||_inf
    double constraint_res;          ///< ||C u - g||_inf
    int krylov_iterations;          ///< Iterations of the last linear solve
    HYPRE_BigInt amgf_subspace = 0; ///< AMGF subspace size (AMGF only)
    double lambda_norm = 0.0;       ///< ||lambda||_2 (the multipliers, global)
    /// Trust region only, at a non-converged feasible point: | ||r_full|| - ||R|| | / ||R|| with
    /// the recovered multipliers, and ||C v - g||_inf / ||g||_inf there
    double merit_identity_error = -1.0;
    double recovered_constraint_res = -1.0;
    /// Trust region only: |x . (J y) - y . (J^T x)| / |x . (J y)| of the condensed Jacobian
    double transpose_error = -1.0;
    /// Trust region only: ||J y - J^T y|| / ||J y|| of the same condensed Jacobian (> 0, so the
    /// transpose check above is not vacuous)
    double transpose_asymmetry = -1.0;
    /// Trust region only: ||[v; lambda*] - same||_inf between Recover() at w right after Mult(w)
    /// and Recover() at w after a Mult() at another point (an exit behind a rejected trial)
    double recover_after_trial_error = -1.0;
    int nonlinear_iterations = 0;
    /// Rigid body modes of the coarse correction in the solve (§14.8)
    int rigid_modes = -1;
    /// Memory per rank (plan §7.2 / 7.4), the largest over the ranks: the constraint's bytes per
    /// surface node (ranks with surface nodes), and per velocity true DOF the bytes of the
    /// periodic operator and solver (or preconditioner) and of the rigid-mode correction
    double constraint_bytes_per_surface_node = 0.0;
    double solver_bytes_per_dof = 0.0;
    double rigid_bytes_per_dof = 0.0;
    /// interior_rank only, the largest over the ranks other than 0 (no boundary vertex): the
    /// constraint's bytes, its rows, and the ranks C_e's communication package sends to
    double interior_constraint_bytes = -1.0;
    int interior_rows = -1;
    int interior_sends = -1;
    /// The ranks C_e's communication package sends to, the largest over all ranks
    int max_sends = -1;
};

/// The 4^3 patch RVE: mesh, order-p vector H1 space (byNODES) and reference coordinates
struct PatchSpace {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::ParGridFunction> X;
};

PatchSpace MakePatchSpace(mfem::Element::Type type,
                          int order,
                          Pattern pattern,
                          bool perturb,
                          const MeshVariant& variant = MeshVariant()) {
    const int n = variant.cells;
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
    PatchSpace p;
    int num_ranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    if (variant.interior_rank && num_ranks > 1) {
        mfem::Array<int> partitioning(serial.GetNE());
        for (int e = 0; e < serial.GetNE(); e++) {
            mfem::Array<int> vertices;
            serial.GetElementVertices(e, vertices);
            bool interior = true;
            for (int v : vertices) {
                const double* x = serial.GetVertex(v);
                for (int d = 0; d < 3; d++) {
                    interior = interior && x[d] > 1e-12 && x[d] < 1.0 - 1e-12;
                }
            }
            partitioning[e] = interior ? 1 : 0;
        }
        p.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial, partitioning.GetData());
    } else {
        p.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
    }
    p.mesh->SetCurvature(order, false, 3, mfem::Ordering::byNODES);
    p.fec = std::make_unique<mfem::H1_FECollection>(order, 3);
    p.fes = std::make_unique<mfem::ParFiniteElementSpace>(
        p.mesh.get(), p.fec.get(), 3, variant.ordering);
    p.X = std::make_unique<mfem::ParGridFunction>(p.fes.get());
    p.mesh->GetNodes(*p.X);
    return p;
}

PatchResult RunPatch(mfem::Element::Type type,
                     int order,
                     Pattern pattern,
                     bool perturb,
                     const PeriodicityMask& mask = PeriodicityMask::Full(),
                     int* num_rotation_pins = nullptr,
                     const MeshVariant& variant = MeshVariant()) {
    PatchSpace space = MakePatchSpace(type, order, pattern, perturb, variant);
    mfem::ParMesh& mesh = *space.mesh;
    mfem::ParFiniteElementSpace& fes = *space.fes;
    mfem::ParGridFunction& X = *space.X;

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
        if (!variant.F_bar.empty()) {
            std::copy(variant.F_bar.begin(), variant.F_bar.end(), &F[0][0]);
        }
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
    using Solve = MeshVariant::Solve;
    const bool matrix_free = variant.solve == Solve::CONDENSED_JACOBI ||
                             variant.solve == Solve::CONDENSED_BLOCK_JACOBI;
    const bool condensed = matrix_free || variant.solve == Solve::CONDENSED_AMG ||
                           variant.solve == Solve::CONDENSED_GMRES ||
                           variant.solve == Solve::CONDENSED_MINRES;
    LinearElasticOperator elastic(*K, constraints.GetCornerTrueDofs(), matrix_free);
    ConstrainedMechOperator op(elastic, constraints);
    mfem::Vector g;
    constraints.RightHandSide(F_minus_I, g);
    op.SetConstraintRightHandSide(g);

    std::shared_ptr<mfem::Solver> tangent;
    bool upper_triangular = false;
    double gamma = 0.0;
    std::shared_ptr<PeriodicAMGF> amgf;
    if (variant.solve == Solve::AMGF) {
        amgf = std::make_shared<PeriodicAMGF>(constraints, 3, true, 0);
        tangent = amgf;
        upper_triangular = true;
        gamma = SaddlePointPreconditioner::DEFAULT_GAMMA;
    } else if (!matrix_free) {
        auto amg = std::make_shared<SystemsBoomerAMG>(3, true);
        amg->SetPrintLevel(0);
        tangent = amg;
        if (variant.augmented) {
            upper_triangular = true;
            gamma = SaddlePointPreconditioner::DEFAULT_GAMMA;
        }
    }
    // Relative tolerances only: an absolute one would depend on the length unit of the mesh
    std::unique_ptr<mfem::IterativeSolver> linear;
    std::unique_ptr<SaddlePointPreconditioner> prec;
    if (condensed) {
        std::shared_ptr<mfem::IterativeSolver> krylov;
        if (variant.solve == Solve::CONDENSED_GMRES) {
            auto gmres = std::make_shared<mfem::GMRESSolver>(MPI_COMM_WORLD);
            gmres->SetKDim(200);
            krylov = gmres;
        } else if (variant.solve == Solve::CONDENSED_MINRES) {
            krylov = std::make_shared<mfem::MINRESSolver>(MPI_COMM_WORLD);
        } else {
            krylov = std::make_shared<mfem::CGSolver>(MPI_COMM_WORLD);
        }
        CondensedSaddlePointSolver::NodeBlocks node_blocks;
        if (variant.solve == Solve::CONDENSED_BLOCK_JACOBI) {
            node_blocks = [&]() -> const mfem::Vector& {
                return elastic.NodeBlocks();
            };
        }
        linear = std::make_unique<CondensedSaddlePointSolver>(
            constraints, krylov, tangent, node_blocks);
        linear->SetMaxIter(3000);
        if (std::getenv("PERIODIC_PATCH_VERBOSE")) {
            krylov->SetPrintLevel(mfem::IterativeSolver::PrintLevel().Summary());
        }
    } else {
        prec = std::make_unique<SaddlePointPreconditioner>(
            constraints, tangent, upper_triangular, gamma);
        auto gmres = std::make_unique<mfem::GMRESSolver>(MPI_COMM_WORLD);
        gmres->SetMaxIter(3000);
        gmres->SetKDim(200);
        gmres->SetPreconditioner(*prec);
        if (std::getenv("PERIODIC_PATCH_VERBOSE")) {
            gmres->SetPrintLevel(mfem::IterativeSolver::PrintLevel().Summary());
        }
        linear = std::move(gmres);
    }
    linear->SetRelTol(variant.linear_rel_tol);
    linear->SetAbsTol(0.0);
    mfem::NewtonSolver newton(MPI_COMM_WORLD);
    newton.SetSolver(*linear);
    newton.SetOperator(op);
    newton.SetRelTol(1e-12);
    newton.SetAbsTol(0.0);
    newton.SetMaxIter(variant.newton_iterations);
    newton.iterative_mode = true;
    if (std::getenv("PERIODIC_PATCH_VERBOSE")) {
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
    PatchResult result;
    if (variant.trust_region) {
        auto* condensed_solver = dynamic_cast<CondensedSaddlePointSolver*>(linear.get());
        EXPECT_NE(condensed_solver, nullptr) << "the trust region needs a condensed solve";
        if (condensed_solver == nullptr) {
            return result;
        }
        auto reduced = std::make_shared<CondensedMechOperator>(op, *condensed_solver);
        auto step = std::make_shared<CondensedStepSolver>(*condensed_solver);
        step->SetRelTol(variant.linear_rel_tol);
        step->SetAbsTol(0.0);
        step->SetMaxIter(3000);
        reduced->SetBase(x);
        const int n = op.GetBlockOffsets()[1];
        // Identities at a non-converged feasible point w (smooth, non-zero)
        {
            mfem::Vector w(n), R(n), Rw(n), x_full(op.GetBlockOffsets()[2]),
                r_full(op.GetBlockOffsets()[2]);
            for (mfem::Vector* v : {&w, &R, &Rw, &x_full, &r_full}) {
                v->UseDevice(true);
            }
            {
                mfem::Vector X_t;
                space.X->GetTrueDofs(X_t);
                const double* xt = X_t.HostRead();
                double* wh = w.HostWrite();
                for (int i = 0; i < n; i++) {
                    wh[i] = 1e-3 * variant.length * std::sin(3.0 * xt[i] / variant.length + i % 3);
                }
            }
            // The solver never moves the essential (pinned corner) DOFs: Z is the identity there
            w.SetSubVector(constraints.GetEssentialTrueDofs(), 0.0);
            reduced->Mult(w, R);
            reduced->Recover(w, x_full);
            // Recover() after the last evaluation was at another point (as after an exit right
            // behind a rejected trial step): it must evaluate again at w and give the same
            // [v; lambda*]
            {
                mfem::Vector w_trial(w), R_trial(n), x_again(op.GetBlockOffsets()[2]);
                w_trial *= 2.0;
                R_trial.UseDevice(true);
                x_again.UseDevice(true);
                reduced->Mult(w_trial, R_trial);
                reduced->Recover(w, x_again);
                x_again -= x_full;
                result.recover_after_trial_error = mfem::GlobalLpNorm(
                    mfem::infinity(), x_again.Normlinf(), MPI_COMM_WORLD);
            }
            op.Mult(x_full, r_full);
            const double norm_R = std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, R, R));
            const double norm_full = std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, r_full, r_full));
            result.merit_identity_error = std::abs(norm_full - norm_R) / norm_R;
            mfem::Vector v(n), Cv(constraints.NumRows());
            v.UseDevice(true);
            exaconstit::periodic::CopyFromBlock(x_full, 0, v);
            constraints.Mult(v, Cv);
            Cv -= g;
            result.recovered_constraint_res =
                mfem::GlobalLpNorm(mfem::infinity(), Cv.Normlinf(), MPI_COMM_WORLD) /
                mfem::GlobalLpNorm(mfem::infinity(), g.Normlinf(), MPI_COMM_WORLD);
            // Transpose consistency of the condensed Jacobian Z^T K Z, with a non-symmetric K (a
            // crystal-plasticity tangent is not symmetric; the elastic one would hide a transpose
            // path that calls Mult)
            reduced->GetGradient(w); // sets up the condensed solver for this point
            NonSymmetricOperator K_ns(
                dynamic_cast<SaddlePointJacobian&>(op.GetGradient(x_full)).GetVelocityBlock());
            SaddlePointJacobian saddle_ns(constraints);
            saddle_ns.SetVelocityBlock(K_ns);
            CondensedMechOperator::Jacobian J(*reduced);
            J.Set(saddle_ns, n);
            mfem::Vector y(n), Jy(n), JTx(n);
            for (mfem::Vector* v2 : {&y, &Jy, &JTx}) {
                v2->UseDevice(true);
            }
            {
                double* yh = y.HostWrite();
                for (int i = 0; i < n; i++) {
                    yh[i] = std::cos(0.37 * i + 0.1);
                }
            }
            J.Mult(y, Jy);
            J.MultTranspose(w, JTx);
            const double a = mfem::InnerProduct(MPI_COMM_WORLD, w, Jy);
            const double b = mfem::InnerProduct(MPI_COMM_WORLD, y, JTx);
            result.transpose_error = std::abs(a - b) / std::abs(a);
            mfem::Vector JTy(n);
            JTy.UseDevice(true);
            J.MultTranspose(y, JTy);
            JTy -= Jy;
            result.transpose_asymmetry = std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, JTy, JTy) /
                                                   mfem::InnerProduct(MPI_COMM_WORLD, Jy, Jy));
        }
        ExaTrustRegionSolver tr(MPI_COMM_WORLD);
        if (variant.trust_radius > 0.0) {
            TrDeltaControl control;
            control.deltaInit = variant.trust_radius;
            control.deltaMax = 1e3 * variant.trust_radius;
            control.deltaMin = 1e-12 * variant.trust_radius;
            tr.SetTrustRegionControl(control);
        }
        tr.SetOperator(std::static_pointer_cast<mfem::Operator>(reduced));
        tr.SetSolver(std::static_pointer_cast<mfem::Solver>(step));
        tr.SetRelTol(1e-12);
        tr.SetAbsTol(0.0);
        tr.SetMaxIter(100);
        tr.iterative_mode = true;
        if (std::getenv("PERIODIC_PATCH_VERBOSE")) {
            tr.SetPrintLevel(1);
        }
        mfem::Vector w(n);
        w.UseDevice(true);
        w = 0.0;
        tr.Mult(zero, w);
        EXPECT_TRUE(tr.GetConverged());
        result.nonlinear_iterations = tr.GetNumIterations();
        reduced->Recover(w, x);
    } else {
        newton.Mult(zero, x);
        if (variant.newton_iterations > 1) {
            EXPECT_TRUE(newton.GetConverged());
        }
        result.nonlinear_iterations = newton.GetNumIterations();
    }

    result.krylov_iterations = linear->GetNumIterations();
    if (auto* condensed_solver = dynamic_cast<CondensedSaddlePointSolver*>(linear.get())) {
        result.rigid_modes = condensed_solver->NumRigidModes();
    } else if (prec) {
        result.rigid_modes = prec->NumRigidModes();
    }
    // The correction is active in every formulation (an empty T would leave B alone and change
    // only the iteration count, which no answer check sees): all six modes on these masks
    EXPECT_EQ(result.rigid_modes, 6);
    {
        mfem::Vector lambda(constraints.NumRows());
        lambda.UseDevice(true);
        exaconstit::periodic::CopyFromBlock(x, op.GetBlockOffsets()[1], lambda);
        result.lambda_norm = std::sqrt(mfem::InnerProduct(MPI_COMM_WORLD, lambda, lambda));
    }
    if (amgf) {
        result.amgf_subspace = amgf->GetSubspaceSize();
    }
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

    // Memory and communication per rank (the counted objects, as SystemDriver reports them)
    {
        std::size_t solver_bytes = op.MemoryBytes();
        std::size_t rigid_bytes = 0;
        if (auto* condensed_solver = dynamic_cast<CondensedSaddlePointSolver*>(linear.get())) {
            solver_bytes += condensed_solver->MemoryBytes();
            rigid_bytes = condensed_solver->RigidModeBytes();
        } else if (prec) {
            solver_bytes += prec->MemoryBytes();
            rigid_bytes = prec->RigidModeBytes();
        }
        const double dofs = std::max(1, fes.GetTrueVSize());
        hypre_ParCSRMatrix* C_e = constraints.GetJacobianBlock();
        if (hypre_ParCSRMatrixCommPkg(C_e) == nullptr) {
            hypre_MatvecCommPkgCreate(C_e);
        }
        const int sends = hypre_ParCSRCommPkgNumSends(hypre_ParCSRMatrixCommPkg(C_e));
        const bool interior = variant.interior_rank && mfem::Mpi::WorldRank() > 0;
        double local_max[7] = {constraints.NumSurfaceNodes() > 0
                                   ? static_cast<double>(constraints.MemoryBytes()) /
                                         constraints.NumSurfaceNodes()
                                   : 0.0,
                               solver_bytes / dofs,
                               rigid_bytes / dofs,
                               interior ? static_cast<double>(constraints.MemoryBytes()) : -1.0,
                               interior ? static_cast<double>(constraints.NumRows()) : -1.0,
                               interior ? static_cast<double>(sends) : -1.0,
                               static_cast<double>(sends)};
        MPI_Allreduce(MPI_IN_PLACE, local_max, 7, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        result.constraint_bytes_per_surface_node = local_max[0];
        result.solver_bytes_per_dof = local_max[1];
        result.rigid_bytes_per_dof = local_max[2];
        result.interior_constraint_bytes = local_max[3];
        result.interior_rows = static_cast<int>(local_max[4]);
        result.interior_sends = static_cast<int>(local_max[5]);
        result.max_sends = static_cast<int>(local_max[6]);
    }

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
        auto amg = std::make_shared<SystemsBoomerAMG>(3, true);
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

/**
 * Theory manual (13.2c), periodic_warm_start.hpp: for a linear material the warm start from a
 * previous state (v_prev, any lambda) to new corner values is the exact solution of the step, so
 * the full residual [K v + C_e^T lambda; C v - g] must vanish once the corners take their values.
 *
 * @param nonzero_previous v_prev = 0 (so R = 0), or a random v_prev with R = K v_prev (essential
 *                         rows zeroed), which exercises the v_prev and R terms of (13.2c)
 * @param condensed        The linear solve: GMRES on the saddle point, or the condensed CG
 */
void CheckWarmStart(bool nonzero_previous, bool condensed) {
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

    // v_prev: zero, or random with the corners at half their new values. deltaF: the change of the
    // corner values. force = R + K_full deltaF with R = K v_prev, essential rows zeroed (what the
    // driver gets from GetUpdateBCsAction()). v_target = v_prev + deltaF.
    mfem::Vector v_prev(num_v), delta_F(num_v), force(num_v), R(num_v), v_target(num_v);
    v_prev = 0.0;
    if (nonzero_previous) {
        v_prev.Randomize(11 + mfem::Mpi::WorldRank());
        v_prev *= 0.01;
    }
    delta_F = 0.0;
    {
        double* p_h = v_prev.HostReadWrite();
        double* d_h = delta_F.HostReadWrite();
        const double* u_h = u_lin.HostRead();
        for (int t : constraints.GetCornerTrueDofs()) {
            p_h[t] = nonzero_previous ? 0.5 * u_h[t] : 0.0;
            d_h[t] = u_h[t] - p_h[t];
        }
    }
    elastic.Mult(v_prev, R);
    K->Mult(delta_F, force);
    force.SetSubVector(constraints.GetCornerTrueDofs(), 0.0);
    force += R;
    v_target = v_prev;
    v_target += delta_F;

    auto amg = std::make_shared<SystemsBoomerAMG>(3, true);
    amg->SetPrintLevel(0);
    SaddlePointPreconditioner prec(constraints, amg, true);
    mfem::GMRESSolver gmres(MPI_COMM_WORLD);
    gmres.SetRelTol(1e-14);
    gmres.SetAbsTol(0.0);
    gmres.SetMaxIter(2000);
    gmres.SetKDim(200);
    gmres.SetPreconditioner(prec);
    auto cg = std::make_shared<mfem::CGSolver>(MPI_COMM_WORLD);
    CondensedSaddlePointSolver condensed_solver(constraints, cg, amg);
    condensed_solver.SetRelTol(1e-14);
    condensed_solver.SetAbsTol(0.0);
    condensed_solver.SetMaxIter(2000);
    mfem::IterativeSolver& linear = condensed
                                        ? static_cast<mfem::IterativeSolver&>(condensed_solver)
                                        : static_cast<mfem::IterativeSolver&>(gmres);
    mfem::Vector r0(num_v + num_l);
    {
        // residual at the start (v = v_target, lambda = 0), the scale of the check
        mfem::Vector start(num_v + num_l);
        start = 0.0;
        exaconstit::periodic::CopyIntoBlock(start, 0, v_target);
        op.Mult(start, r0);
    }
    // Start from arbitrary multipliers: the step is linear, so the result must not depend on
    // them, and the C_e^T lambda term of the force block is exercised
    mfem::Vector lambda(num_l), dv;
    lambda.Randomize(5);
    lambda *= 100.0;
    exaconstit::periodic::SolvePeriodicWarmStart(
        constraints,
        elastic.GetGradient(v_target),
        force,
        v_target,
        g,
        lambda,
        dv,
        [&](mfem::Operator& A, const mfem::Vector& rhs, mfem::Vector& sol) {
            linear.SetOperator(A);
            linear.Mult(rhs, sol);
        });
    ASSERT_TRUE(linear.GetConverged());

    // v = v_prev - dv, then the corners take their new values
    mfem::Vector v(v_prev);
    v -= dv;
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

TEST(PeriodicPatchWarmStart, LinearStepIsExact) {
    CheckWarmStart(false, false);
}

TEST(PeriodicPatchWarmStart, FromAPreviousStateIsExact) {
    CheckWarmStart(true, false);
}

TEST(PeriodicPatchWarmStart, CondensedSolveIsExact) {
    CheckWarmStart(true, true);
}

#if defined(MFEM_USE_nmUPERLU)
TEST(PeriodicPatchAmgf, SolvesHeterogeneousRve) {
    // AMGF on the augmented velocity block (SuperLU_DIST on the constraint DOFs) must solve the
    // heterogeneous patch problems to the same answer as AMG, on any rank count
    for (const Pattern pattern : {Pattern::STRIP, Pattern::CHECKERBOARD}) {
        for (const bool perturb : {false, true}) {
            MeshVariant amgf;
            amgf.solve = MeshVariant::Solve::AMGF;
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

TEST(PeriodicPatchAmgf, SubspaceIsTheConstrainedSurface) {
    // 4^3 hex box: 98 surface nodes. Full periodicity couples all of them but the 8 pinned
    // corners, in 3 components: 270. x faces only: their 50 nodes but the 8 corners: 126.
    MeshVariant amgf;
    amgf.solve = MeshVariant::Solve::AMGF;
    const PatchResult full = RunPatch(mfem::Element::HEXAHEDRON,
                                      1,
                                      Pattern::CHECKERBOARD,
                                      false,
                                      PeriodicityMask::Full(),
                                      nullptr,
                                      amgf);
    EXPECT_EQ(full.amgf_subspace, 270);
    PeriodicityMask x_only;
    x_only.face_pair = {{{true, true, true}, {false, false, false}, {false, false, false}}};
    const PatchResult x = RunPatch(
        mfem::Element::HEXAHEDRON, 1, Pattern::CHECKERBOARD, false, x_only, nullptr, amgf);
    EXPECT_EQ(x.amgf_subspace, 126);
}

TEST(PeriodicPatchAmgf, RankWithEmptySubspace) {
    // 6^3 box; with 2 or more ranks, rank 1 owns only elements without a boundary vertex, so its
    // part of the AMGF subspace (and of SuperLU's matrix) is empty; ranks 2 and up own nothing.
    // The answer must still be AMG's.
    MeshVariant amg, amgf;
    amg.cells = amgf.cells = 6;
    amg.interior_rank = amgf.interior_rank = true;
    amgf.solve = MeshVariant::Solve::AMGF;
    const PatchResult a = RunPatch(
        mfem::Element::HEXAHEDRON, 1, Pattern::STRIP, false, PeriodicityMask::Full(), nullptr, amg);
    const PatchResult f = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::STRIP,
                                   false,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   amgf);
    EXPECT_LT(f.constraint_res, 1e-9);
    EXPECT_NEAR(f.fluctuation, a.fluctuation, 1e-9 * a.fluctuation);
}
#endif

TEST_P(PeriodicPatchTest, CondensedSolveMatchesSaddlePoint) {
    // The condensation (theory manual §14.7) is an exact solve of the same Newton step: CG on the
    // condensed system, with AMG on its assembled matrix (full assembly) or Jacobi on its
    // approximate diagonal with a matrix-free K_e (the EA / PA path), must give the saddle-point
    // answer, and the constraint must hold
    const auto [type, order, pattern, perturb] = GetParam();
    const PatchResult reference = RunPatch(type, order, pattern, perturb);
    for (const auto solve : {MeshVariant::Solve::CONDENSED_AMG,
                             MeshVariant::Solve::CONDENSED_JACOBI,
                             MeshVariant::Solve::CONDENSED_BLOCK_JACOBI,
                             MeshVariant::Solve::CONDENSED_GMRES,
                             MeshVariant::Solve::CONDENSED_MINRES}) {
        MeshVariant variant;
        variant.solve = solve;
        const PatchResult r = RunPatch(
            type, order, pattern, perturb, PeriodicityMask::Full(), nullptr, variant);
        EXPECT_LT(r.constraint_res, 1e-9);
        EXPECT_NEAR(r.average_F_error, reference.average_F_error, 1e-9);
        EXPECT_NEAR(r.fluctuation, reference.fluctuation, 1e-8 * reference.fluctuation + 1e-10)
            << "condensed variant " << static_cast<int>(solve);
        EXPECT_NEAR(r.lambda_norm, reference.lambda_norm, 1e-7 * reference.lambda_norm + 1e-12)
            << "multipliers, condensed variant " << static_cast<int>(solve);
    }
}

TEST(PeriodicCondensation, NullSpaceIdentities) {
    // For Q = E_nm C_nm^-1 and Z = I - Q C_e (§14.7), on matching and non-matching hex and tet
    // meshes, orders 1 and 2, full and partial masks:
    //   C_e Q = I                 (Q r_lambda satisfies the constraint rows)
    //   C_e Z = 0                 (Z w satisfies the homogeneous constraint)
    //   (Z x)_R = x_R             (Z keeps the non-non-mortar entries)
    //   Z (mask_S o x) = 0        (Z ignores the non-mortar entries)
    PeriodicityMask xy;
    xy.face_pair = {{{true, true, false}, {true, true, false}, {false, false, false}}};
    PeriodicityMask x_only;
    x_only.face_pair = {{{true, true, true}, {false, false, false}, {false, false, false}}};
    for (const auto type : {mfem::Element::HEXAHEDRON, mfem::Element::TETRAHEDRON}) {
        for (const int order : {1, 2}) {
            for (const bool perturb : {false, true}) {
                for (const PeriodicityMask& mask : {PeriodicityMask::Full(), xy, x_only}) {
                    PatchSpace space = MakePatchSpace(type, order, Pattern::HOMOGENEOUS, perturb);
                    PeriodicConstraints constraints(*space.fes, *space.X, mask);
                    auto cg = std::make_shared<mfem::CGSolver>(MPI_COMM_WORLD);
                    CondensedSaddlePointSolver solver(constraints, cg, nullptr);
                    const mfem::HypreParMatrix& C = constraints.GetJacobianBlock();
                    solver.Setup();
                    const int num_v = C.Width(), num_rows = C.Height();

                    mfem::Vector y(num_rows), x(num_v), Qy(num_v), CQy(num_rows);
                    mfem::Vector Zx(num_v), CZx(num_rows), Cx(num_rows), xs(num_v), Zxs(num_v);
                    for (mfem::Vector* v : {&y, &x, &Qy, &CQy, &Zx, &CZx, &Cx, &xs, &Zxs}) {
                        v->UseDevice(true);
                    }
                    y.Randomize(1 + mfem::Mpi::WorldRank());
                    x.Randomize(7 + mfem::Mpi::WorldRank());
                    {
                        double* x_h = x.HostReadWrite();
                        const mfem::Array<int>& ess = constraints.GetEssentialTrueDofs();
                        const int* ess_h = ess.HostRead(); // read on the device by the Jacobi
                        for (int k = 0; k < ess.Size(); k++) {
                            x_h[ess_h[k]] = 0.0; // C_e has no essential columns anyway
                        }
                    }
                    solver.ApplyQ(y, Qy);
                    C.Mult(Qy, CQy);
                    CQy -= y;
                    solver.ApplyZ(x, Zx);
                    C.Mult(Zx, CZx);
                    C.Mult(x, Cx);
                    // Host loop through Host* pointers (the vectors were last used on the device)
                    double keep_error = 0.0;
                    {
                        // An empty mask: no non-mortar DOF on this rank
                        const mfem::Vector& nonmortar_mask = solver.GetNonmortarMask();
                        const double* mask_h = nonmortar_mask.Size() > 0 ? nonmortar_mask.HostRead()
                                                                         : nullptr;
                        const double* x_h = x.HostRead();
                        const double* Zx_h = Zx.HostRead();
                        double* xs_h = xs.HostWrite();
                        for (int j = 0; j < num_v; j++) {
                            const double m = mask_h ? mask_h[j] : 0.0;
                            xs_h[j] = m * x_h[j];
                            if (m == 0.0) {
                                keep_error = std::max(keep_error, std::abs(Zx_h[j] - x_h[j]));
                            }
                        }
                    }
                    solver.ApplyZ(xs, Zxs);
                    auto global_max = [](const mfem::Vector& v) {
                        return mfem::GlobalLpNorm(mfem::infinity(), v.Normlinf(), MPI_COMM_WORLD);
                    };
                    keep_error = mfem::GlobalLpNorm(mfem::infinity(), keep_error, MPI_COMM_WORLD);
                    const std::string where = std::string(type == mfem::Element::HEXAHEDRON
                                                              ? "hex"
                                                              : "tet") +
                                              " p" + std::to_string(order) +
                                              (perturb ? " non-matching" : " matching");
                    EXPECT_LT(global_max(CQy), 1e-11 * global_max(y)) << where;
                    EXPECT_LT(global_max(CZx), 1e-11 * global_max(Cx)) << where;
                    EXPECT_EQ(keep_error, 0.0) << where;
                    EXPECT_LT(global_max(Zxs), 1e-11 * global_max(xs)) << where;
                    EXPECT_GE(solver.GetSeriesLength(), 0);
                    EXPECT_LE(solver.GetSeriesLength(), 3);
                    if (mfem::Mpi::Root() && order == 1 && !perturb && mask.face_pair[1][1]) {
                        std::cout << "  " << where << ": series length " << solver.GetSeriesLength()
                                  << "\n";
                    }
                }
            }
        }
    }
}

TEST(PeriodicCondensation, BlockJacobiBlocksAreExactOnMatchingFaces) {
    // The node blocks the condensed block Jacobi is built from (theory manual §14.7) against the
    // exact node blocks of Z^T K_e Z + Pi_nm Delta, column by column. On matching faces no two
    // non-mortar DOFs fed by the same mortar node share an element, so they must agree to
    // round-off; checked for both velocity orderings and a partial mask (x and y periodic, z not).
    // One rank: the exact blocks come from one unit vector at a time.
    if (mfem::Mpi::WorldSize() > 1) {
        GTEST_SKIP() << "the exact blocks are computed on one rank";
    }
    PeriodicityMask xy;
    xy.face_pair = {{{true, true, false}, {true, true, false}, {false, false, false}}};
    for (const auto ordering : {mfem::Ordering::byNODES, mfem::Ordering::byVDIM}) {
        for (const PeriodicityMask& mask : {PeriodicityMask::Full(), xy}) {
            MeshVariant variant;
            variant.cells = 3;
            variant.ordering = ordering;
            PatchSpace space = MakePatchSpace(
                mfem::Element::HEXAHEDRON, 1, Pattern::CHECKERBOARD, false, variant);
            mfem::ConstantCoefficient lambda(1.0e3), mu(0.7e3);
            mfem::ParBilinearForm a(space.fes.get());
            a.AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
            a.Assemble();
            a.Finalize();
            std::unique_ptr<mfem::HypreParMatrix> K(a.ParallelAssemble());
            PeriodicConstraints constraints(*space.fes, *space.X, mask);
            const bool by_vdim = ordering == mfem::Ordering::byVDIM;
            LinearElasticOperator elastic(*K, constraints.GetEssentialTrueDofs(), true);
            ConstrainedMechOperator op(elastic, constraints);
            auto cg = std::make_shared<mfem::CGSolver>(MPI_COMM_WORLD);
            CondensedSaddlePointSolver solver(
                constraints, cg, nullptr, [&]() -> const mfem::Vector& {
                    return elastic.NodeBlocks(by_vdim);
                });
            mfem::Vector x(op.Height());
            x = 0.0;
            solver.SetOperator(op.GetGradient(x));
            const mfem::Vector& approx = solver.GetCondensedBlocks();
            const double* approx_h = approx.HostRead();

            // Exact: column j of A = Z^T K_e Z + Pi_nm Delta
            const mfem::Operator& K_e = elastic.GetGradient(x);
            const int n = K_e.Height();
            mfem::Vector diag(n), e(n), Ze(n), KZe(n), Ae(n);
            for (mfem::Vector* v : {&diag, &e, &Ze, &KZe, &Ae}) {
                v->UseDevice(true);
            }
            K_e.AssembleDiagonal(diag);
            double worst = 0.0, scale = 0.0;
            for (int j = 0; j < n; j++) {
                e = 0.0;
                e.HostReadWrite()[j] = 1.0;
                solver.ApplyZ(e, Ze);
                K_e.Mult(Ze, KZe);
                solver.ApplyZt(KZe, Ae);
                const double* A_h = Ae.HostRead();
                // An empty mask: no non-mortar DOF on this rank
                const mfem::Vector& nonmortar_mask = solver.GetNonmortarMask();
                const double* mask_h = nonmortar_mask.Size() > 0 ? nonmortar_mask.HostRead()
                                                                 : nullptr;
                const double* diag_h = diag.HostRead();
                // Entry (i, j) of the blocks: i = (n, c), j = (n, c + s) -> vector s at i
                for (int shift = 0; shift < 3; shift++) {
                    const int i = ShiftedComponentIndex(j, n, by_vdim, 3 - shift);
                    double exact = A_h[i] + (i == j && mask_h ? mask_h[j] * diag_h[j] : 0.0);
                    scale = std::max(scale, std::abs(exact));
                    worst = std::max(worst, std::abs(approx_h[shift * n + i] - exact));
                }
            }
            EXPECT_LT(worst, 1e-10 * scale)
                << (by_vdim ? "byVDIM" : "byNODES") << (mask.face_pair[2][2] ? ", full" : ", xy");
        }
    }
}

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
    // The condensed solve on the graded mesh: the same answer
    for (const auto solve :
         {MeshVariant::Solve::CONDENSED_AMG, MeshVariant::Solve::CONDENSED_JACOBI}) {
        MeshVariant v = graded;
        v.solve = solve;
        const PatchResult c = RunPatch(
            GetParam(), 1, Pattern::CHECKERBOARD, false, PeriodicityMask::Full(), nullptr, v);
        EXPECT_LT(c.constraint_res, 1e-9);
        EXPECT_NEAR(c.fluctuation, h.fluctuation, 1e-8 * h.fluctuation);
    }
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
    // The condensed solve (its round-off drop is dimensionless) in the same boxes
    for (int k = 0; k < 3; k++) {
        MeshVariant v;
        v.length = lengths[k];
        v.solve = MeshVariant::Solve::CONDENSED_JACOBI;
        const PatchResult c = RunPatch(
            GetParam(), 1, Pattern::STRIP, true, PeriodicityMask::Full(), nullptr, v);
        EXPECT_LT(c.constraint_res, 1e-9 * std::pow(lengths[k], 3));
        EXPECT_NEAR(c.fluctuation, r[k].fluctuation, 1e-8 * r[k].fluctuation)
            << "condensed, box edge " << lengths[k];
    }
}

TEST(PeriodicCondensation, ConstraintHoldsAtAnyKrylovTolerance) {
    // One Newton step with a loose linear tolerance (1e-3): the condensed step satisfies the
    // constraint rows exactly (only the velocity on the constrained subspace is approximate),
    // while the saddle-point step leaves a constraint residual of the order of the tolerance
    MeshVariant condensed, saddle;
    condensed.solve = MeshVariant::Solve::CONDENSED_AMG;
    for (MeshVariant* v : {&condensed, &saddle}) {
        v->linear_rel_tol = 1e-3;
        v->newton_iterations = 1;
    }
    const PatchResult c = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::CHECKERBOARD,
                                   true,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   condensed);
    const PatchResult s = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::CHECKERBOARD,
                                   true,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   saddle);
    if (mfem::Mpi::Root()) {
        std::cout << "  ||C u - g||_inf after one loose step: condensed " << c.constraint_res
                  << ", saddle point " << s.constraint_res << "\n";
    }
    EXPECT_LT(c.constraint_res, 1e-12);
    EXPECT_GT(s.constraint_res, 1e3 * c.constraint_res);
}

TEST(PeriodicCondensation, RankWithoutBoundary) {
    // 6^3 box; with 2 or more ranks, rank 1 owns only elements without a boundary vertex (no
    // constraint rows, no non-mortar DOFs), ranks 2 and up own nothing: the condensed solves must
    // give the saddle-point answer
    MeshVariant reference;
    reference.cells = 6;
    reference.interior_rank = true;
    const PatchResult a = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::STRIP,
                                   false,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   reference);
    for (const auto solve :
         {MeshVariant::Solve::CONDENSED_AMG, MeshVariant::Solve::CONDENSED_BLOCK_JACOBI}) {
        MeshVariant v = reference;
        v.solve = solve;
        const PatchResult c = RunPatch(mfem::Element::HEXAHEDRON,
                                       1,
                                       Pattern::STRIP,
                                       false,
                                       PeriodicityMask::Full(),
                                       nullptr,
                                       v);
        EXPECT_LT(c.constraint_res, 1e-9);
        EXPECT_NEAR(c.fluctuation, a.fluctuation, 1e-8 * a.fluctuation);
        EXPECT_NEAR(c.lambda_norm, a.lambda_norm, 1e-7 * a.lambda_norm);
    }
}

TEST(PeriodicScaling, InteriorRanksHoldAndSendNothing) {
    // Plan §7.1 and §7.4 item 3. 6^3 box; with 2 or more ranks, rank 1 owns only elements without
    // a boundary vertex and ranks 2 and up own nothing. Those ranks hold no constraint row and
    // only the empty constraint objects (a few hundred bytes), and C_e's communication package
    // sends nothing from them. Every rank sends to at most its 26 neighbours of a 3D partition
    // (the testable form of "messages per rank flat in P", §7.4 item 1).
    if (mfem::Mpi::WorldSize() < 2) {
        GTEST_SKIP() << "needs 2 or more ranks";
    }
    for (const auto solve : {MeshVariant::Solve::CONDENSED_AMG, MeshVariant::Solve::AMG}) {
        MeshVariant v;
        v.cells = 6;
        v.interior_rank = true;
        v.solve = solve;
        const PatchResult r = RunPatch(mfem::Element::HEXAHEDRON,
                                       1,
                                       Pattern::STRIP,
                                       false,
                                       PeriodicityMask::Full(),
                                       nullptr,
                                       v);
        SCOPED_TRACE(solve == MeshVariant::Solve::AMG ? "saddle point" : "condensed");
        EXPECT_LT(r.constraint_res, 1e-9);
        EXPECT_EQ(r.interior_rows, 0);
        EXPECT_LT(r.interior_constraint_bytes, 1024.0);
        EXPECT_EQ(r.interior_sends, 0);
        EXPECT_LE(r.max_sends, 26);
    }
}

TEST(PeriodicScaling, MemoryPerSurfaceNodeAndPerDof) {
    // Plan §7.2 as densities that hold at any mesh size and rank count, so a test-size mesh can
    // check them: the constraint is sized by the rank's surface nodes, the periodic operator and
    // solver by its velocity DOFs (a container sized by the global boundary or by the number of
    // ranks, or a growing set of velocity-sized vectors, breaks them). Here the constraint holds
    // 0.9-1.0 kB per surface node (0.7 kB on the larger meshes of the phase 10 study), the
    // operator and solver 100-240 bytes per DOF (more on small meshes, where the solvers'
    // boundary-sized matrices weigh more per DOF), the rigid-mode correction its 2 k + 1 = 13
    // vectors (104 bytes per DOF) and a few k x k blocks. A container of the global boundary
    // shows at 4 ranks as about 4 times the constraint density, and a second set of the solver's
    // work vectors (about 25) as 200 more bytes per DOF.
    for (const int cells : {4, 8}) {
        for (const auto solve : {MeshVariant::Solve::CONDENSED_AMG, MeshVariant::Solve::AMG}) {
            MeshVariant v;
            v.cells = cells;
            v.solve = solve;
            const PatchResult r = RunPatch(mfem::Element::HEXAHEDRON,
                                           1,
                                           Pattern::STRIP,
                                           false,
                                           PeriodicityMask::Full(),
                                           nullptr,
                                           v);
            SCOPED_TRACE(std::to_string(cells) + "^3, " +
                         (solve == MeshVariant::Solve::AMG ? "saddle point" : "condensed"));
            if (mfem::Mpi::Root()) {
                std::cout << "  " << cells << "^3: constraint "
                          << r.constraint_bytes_per_surface_node << " B per surface node, solver "
                          << r.solver_bytes_per_dof << " B per DOF, rigid-mode "
                          << r.rigid_bytes_per_dof << " B per DOF\n";
            }
            EXPECT_LT(r.constraint_bytes_per_surface_node, 1536.0);
            EXPECT_LT(r.solver_bytes_per_dof, 400.0);
            EXPECT_LT(r.rigid_bytes_per_dof,
                      160.0); // T, A T, r1: 13 x 8 B (one-reduction: 18 x 8 B)
        }
    }
}

TEST(PeriodicCondensation, TrustRegionOnTheCondensedResidual) {
    // ExaTrustRegionSolver on CondensedMechOperator (theory manual §14.9), against MFEM's Newton
    // on the saddle-point system, for full periodicity and periodicity in z only (the uniaxial
    // setup), with AMG on the assembled condensed matrix and Jacobi on the matrix-free one:
    // - the merit identity ||[F + C_e^T lambda*; C v - g]|| = ||Z^T F|| at a non-converged
    //   feasible point, where the recovered velocity satisfies the constraint exactly;
    // - x . (J y) = y . (J^T x) for the condensed Jacobian with a non-symmetric velocity block
    //   (and J y != J^T y, so the check can fail);
    // - Recover() gives the same [v; lambda*] when the last residual evaluation was at another
    //   point, as after the solver stops right behind a rejected trial step;
    // - the same solution and multipliers as Newton, with the constraint holding.
    PeriodicityMask z_only;
    z_only.face_pair = {{{false, false, true}, {false, false, true}, {false, false, true}}};
    for (const PeriodicityMask& mask : {PeriodicityMask::Full(), z_only}) {
        MeshVariant reference;
        const PatchResult a = RunPatch(
            mfem::Element::HEXAHEDRON, 1, Pattern::CHECKERBOARD, true, mask, nullptr, reference);
        for (const auto solve :
             {MeshVariant::Solve::CONDENSED_AMG, MeshVariant::Solve::CONDENSED_JACOBI}) {
            MeshVariant v;
            v.solve = solve;
            v.trust_region = true;
            v.trust_radius = 10.0; // larger than the step: the linear problem takes Newton steps
            const PatchResult t = RunPatch(
                mfem::Element::HEXAHEDRON, 1, Pattern::CHECKERBOARD, true, mask, nullptr, v);
            if (mfem::Mpi::Root()) {
                std::cout << "  trust region: " << t.nonlinear_iterations
                          << " iterations, merit identity error " << t.merit_identity_error
                          << ", transpose error " << t.transpose_error << "\n";
            }
            EXPECT_LT(t.merit_identity_error, 1e-10);
            EXPECT_LT(t.recovered_constraint_res, 1e-12);
            EXPECT_LT(t.transpose_error, 1e-10);
            EXPECT_GT(t.transpose_asymmetry, 1e-3);      // the check runs on a non-symmetric J
            EXPECT_EQ(t.recover_after_trial_error, 0.0); // evaluated again at w: bitwise equal
            EXPECT_LT(t.constraint_res, 1e-9);
            EXPECT_NEAR(t.fluctuation, a.fluctuation, 1e-8 * a.fluctuation);
            EXPECT_NEAR(t.lambda_norm, a.lambda_norm, 1e-7 * a.lambda_norm);
        }
    }
}

TEST(PeriodicCondensation, TrustRegionInAnotherLengthUnit) {
    // The same box 1000 times larger (and a radius in the same unit): the merit is a force, so
    // the trust-region path and the fluctuation (relative to the box) are unchanged
    MeshVariant unit, large;
    for (MeshVariant* v : {&unit, &large}) {
        v->solve = MeshVariant::Solve::CONDENSED_AMG;
        v->trust_region = true;
    }
    unit.trust_radius = 0.01;
    large.length = 1000.0;
    large.trust_radius = 0.01 * large.length;
    const PatchResult a = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::STRIP,
                                   false,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   unit);
    const PatchResult b = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::STRIP,
                                   false,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   large);
    if (mfem::Mpi::Root()) {
        std::cout << "  trust-region iterations: length 1: " << a.nonlinear_iterations
                  << ", length 1000: " << b.nonlinear_iterations << "\n";
    }
    EXPECT_EQ(a.nonlinear_iterations, b.nonlinear_iterations);
    EXPECT_NEAR(b.fluctuation / large.length, a.fluctuation, 1e-8 * a.fluctuation);
    // The small radius forces Cauchy / dogleg steps (more iterations than Newton's) and
    // Recover() after them: the answer is still Newton's
    MeshVariant newton;
    newton.solve = MeshVariant::Solve::CONDENSED_AMG;
    const PatchResult n = RunPatch(mfem::Element::HEXAHEDRON,
                                   1,
                                   Pattern::STRIP,
                                   false,
                                   PeriodicityMask::Full(),
                                   nullptr,
                                   newton);
    EXPECT_GT(a.nonlinear_iterations, n.nonlinear_iterations);
    EXPECT_NEAR(a.fluctuation, n.fluctuation, 1e-8 * n.fluctuation);
    EXPECT_NEAR(a.lambda_norm, n.lambda_norm, 1e-7 * n.lambda_norm);
    EXPECT_LT(a.constraint_res, 1e-9);
}

TEST_P(PeriodicPatchMeshTest, HigherOrderPatchTestOnNonMatchingFaces) {
    // Order p >= 2 on non-matching faces (theory manual §9.7): the multipliers are built from the
    // linear (LOR) shape functions of the refined boundary elements but made biorthogonal to the
    // order-p shape functions, and the coupling integrates the order-p shapes on both sides. A
    // constant traction is then balanced exactly (the consistent nodal forces int N_j^(p) sigma n,
    // zero at the tri-6 vertices), so the homogeneous RVE is solved by the affine field and the
    // average theorem holds to round-off, at every refinement, on the saddle-point and the
    // condensed formulations. The y = 1 face is perturbed in plane (4^3, 8^3), or the mesh graded
    // so that every face pair differs. Also on the xy mask (z faces free, F_bar with the z
    // tractions zero, so the affine field is still the solution) and at order 3.
    const mfem::Element::Type type = GetParam();
    using Solve = MeshVariant::Solve;
    struct Case {
        Pattern pattern;
        int cells;
        bool graded;
        Solve solve;
        int order = 2;
        bool xy_mask = false;
    };
    const Case cases[] = {
        {Pattern::HOMOGENEOUS, 4, false, Solve::AMG},
        {Pattern::HOMOGENEOUS, 4, false, Solve::CONDENSED_AMG},
        {Pattern::HOMOGENEOUS, 8, false, Solve::AMG},
        {Pattern::HOMOGENEOUS, 4, true, Solve::AMG},
        {Pattern::HOMOGENEOUS, 4, true, Solve::CONDENSED_JACOBI},
        {Pattern::HOMOGENEOUS, 4, false, Solve::AMG, 2, true},
        {Pattern::HOMOGENEOUS, 4, true, Solve::CONDENSED_AMG, 2, true},
        {Pattern::HOMOGENEOUS, 4, false, Solve::AMG, 3},
        {Pattern::HOMOGENEOUS, 4, true, Solve::CONDENSED_AMG, 3},
        {Pattern::STRIP, 4, false, Solve::AMG},
        {Pattern::STRIP, 4, false, Solve::CONDENSED_AMG},
        {Pattern::CHECKERBOARD, 4, false, Solve::AMG},
        {Pattern::CHECKERBOARD, 8, false, Solve::CONDENSED_AMG},
        {Pattern::CHECKERBOARD, 4, true, Solve::CONDENSED_AMG},
    };
    // xy mask: x and y face pairs tie x and y, the z faces are free. With sigma_xz = sigma_yz =
    // sigma_zz = 0 (eps_zz = -nu / (1 - nu) (eps_xx + eps_yy), nu = 0.3, no z shear) the affine
    // field satisfies the free faces too.
    PeriodicityMask xy;
    xy.face_pair = {{{true, true, false}, {true, true, false}, {false, false, false}}};
    const double eps_zz = -0.3 / 0.7 * (0.05 - 0.03);
    const std::vector<double> F_xy = {1.05, 0.02, 0.0, 0.01, 0.97, 0.0, 0.0, 0.0, 1.0 + eps_zz};
    const char* names[] = {"homogeneous", "strip", "checkerboard"};
    for (const Case& c : cases) {
        MeshVariant variant;
        variant.cells = c.cells;
        variant.graded = c.graded;
        variant.solve = c.solve;
        if (c.xy_mask) {
            variant.F_bar = F_xy;
        }
        // Graded: the faces differ through the grading, no extra perturbation
        const PatchResult r = RunPatch(type,
                                       c.order,
                                       c.pattern,
                                       !c.graded,
                                       c.xy_mask ? xy : PeriodicityMask::Full(),
                                       nullptr,
                                       variant);
        if (mfem::Mpi::Root()) {
            std::cout << "  order " << c.order << ", " << (c.graded ? "graded" : "perturbed")
                      << (c.xy_mask ? ", xy mask" : "") << ", "
                      << names[static_cast<int>(c.pattern)] << ", " << c.cells << "^3, solve "
                      << static_cast<int>(c.solve) << ": ||u - u_lin||_inf = " << r.fluctuation
                      << ", ||<F> - F_bar||_inf = " << r.average_F_error
                      << ", ||C u - g||_inf = " << r.constraint_res << "\n";
        }
        EXPECT_LT(r.constraint_res, 1e-9);
        EXPECT_LT(r.average_F_error, 1e-9);
        if (c.pattern == Pattern::HOMOGENEOUS) {
            EXPECT_LT(r.fluctuation, 1e-9) << "homogeneous RVE: the affine field is the solution";
        } else {
            EXPECT_GT(r.fluctuation, 1e-3);
        }
    }
}

TEST_P(PeriodicPatchMeshTest, OrderTwoStripIsTheLaminate) {
    // The strip (x < 1/2 soft, E = 70e3 / 350e3, nu = 0.3, F_bar = diag(1.2, 0.95, 0.95)) is a
    // laminate with its interface on element faces: the exact solution is u_lin + w(x) e_x with w
    // periodic and piecewise linear, eps_xx = 0.2 + w'. Equal strains along the interface and a
    // continuous sigma_xx give 0.7 eps_1 - 0.03 = 5 (0.7 eps_2 - 0.03) with (eps_1 + eps_2) / 2 =
    // 0.2, so eps_1 = 1.28 / 4.2 and ||w||_inf = w(1/2) = (eps_1 - 0.2) / 2 = 11/210. The order-2
    // space holds it exactly, so on matching faces the solution is exact (saddle point and
    // condensed). On the perturbed non-matching faces the interface is no longer planar near
    // y = 1 and the dual multipliers do not reproduce a traction that jumps across an element
    // edge, so the answer is not the laminate: 0.17 % below it on hexes, 0.22 % on tets at 4^3
    // (the order-1 non-matching hex value of the old prototype is 1 % below it).
    const mfem::Element::Type type = GetParam();
    const double laminate = 11.0 / 210.0;
    for (const auto solve : {MeshVariant::Solve::AMG, MeshVariant::Solve::CONDENSED_AMG}) {
        MeshVariant variant;
        variant.solve = solve;
        const PatchResult matching = RunPatch(
            type, 2, Pattern::STRIP, false, PeriodicityMask::Full(), nullptr, variant);
        const PatchResult perturbed = RunPatch(
            type, 2, Pattern::STRIP, true, PeriodicityMask::Full(), nullptr, variant);
        if (mfem::Mpi::Root()) {
            const auto precision = std::cout.precision(15);
            std::cout << "  order-2 strip, solve " << static_cast<int>(solve) << ": matching "
                      << matching.fluctuation << ", non-matching " << perturbed.fluctuation
                      << ", laminate " << laminate << "\n";
            std::cout.precision(precision);
        }
        EXPECT_NEAR(matching.fluctuation, laminate, 1e-9 * laminate);
        EXPECT_NEAR(perturbed.fluctuation, laminate, 5e-3 * laminate);
        EXPECT_LT(perturbed.average_F_error, 1e-9);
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
