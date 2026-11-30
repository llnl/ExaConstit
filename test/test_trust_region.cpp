#include "solvers/trust_region_solver.hpp"

#include "mfem.hpp"

#include <cmath>
#include <cstdlib>
#include <memory>

#include <gtest/gtest.h>

/**
 * @file test_trust_region.cpp
 * @brief ExaTrustRegionSolver with rejected steps, and its exit after a rejected step
 *
 * The test system F(x) = [atan(10 (x0 - 1)); x1 + x0^2 / 2 - 2] has its root at (1, 1.5). From
 * x = 0 the atan is nearly flat, so the full Newton step overshoots to x0 of about 15, where the
 * residual is far larger: with a large initial radius that trial step is rejected. The tests
 * check that the solver then converges, and that when it stops right after a rejected step
 * (the minimum radius reached) it returns the last accepted iterate and its residual norm, not
 * the trial point. The operator's last evaluation is then at the rejected trial point, which is
 * why callers that reuse the residual of the last evaluation (CondensedMechOperator::Recover())
 * must evaluate again at the returned x.
 */

namespace {

class AtanSystem : public mfem::Operator {
public:
    AtanSystem() : mfem::Operator(2), m_jacobian(2) {}

    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        const double* xh = x.HostRead();
        y.SetSize(2);
        double* yh = y.HostWrite();
        yh[0] = std::atan(10.0 * (xh[0] - 1.0));
        yh[1] = xh[1] + 0.5 * xh[0] * xh[0] - 2.0;
        m_last_x = x;
        m_evaluations++;
    }

    mfem::Operator& GetGradient(const mfem::Vector& x) const override {
        const double* xh = x.HostRead();
        const double s = 10.0 * (xh[0] - 1.0);
        m_jacobian = 0.0;
        m_jacobian(0, 0) = 10.0 / (1.0 + s * s);
        m_jacobian(1, 0) = xh[0];
        m_jacobian(1, 1) = 1.0;
        return m_jacobian;
    }

    int Evaluations() const {
        return m_evaluations;
    }
    const mfem::Vector& LastEvaluated() const {
        return m_last_x;
    }

private:
    mutable mfem::DenseMatrix m_jacobian;
    mutable mfem::Vector m_last_x;
    mutable int m_evaluations = 0;
};

/// Direct solve of the 2 x 2 Jacobian (the trust-region solver's linear solver)
class DenseDirectSolver : public mfem::Solver {
public:
    void SetOperator(const mfem::Operator& op) override {
        const auto* A = dynamic_cast<const mfem::DenseMatrix*>(&op);
        MFEM_VERIFY(A != nullptr, "DenseDirectSolver needs a DenseMatrix");
        height = width = A->Height();
        m_inverse = std::make_unique<mfem::DenseMatrixInverse>(*A);
    }
    void Mult(const mfem::Vector& b, mfem::Vector& x) const override {
        x.SetSize(b.Size());
        m_inverse->Mult(b, x);
    }

private:
    std::unique_ptr<mfem::DenseMatrixInverse> m_inverse;
};

struct Solve {
    std::shared_ptr<AtanSystem> op = std::make_shared<AtanSystem>();
    ExaTrustRegionSolver solver{MPI_COMM_SELF};
    mfem::Vector x = mfem::Vector(2);

    explicit Solve(const double delta_min) {
        TrDeltaControl control;
        control.deltaInit = 100.0; // the full Newton step (length about 15) is tried first
        control.deltaMax = 1000.0;
        control.deltaMin = delta_min;
        solver.SetTrustRegionControl(control);
        solver.SetOperator(std::static_pointer_cast<mfem::Operator>(op));
        solver.SetSolver(
            std::static_pointer_cast<mfem::Solver>(std::make_shared<DenseDirectSolver>()));
        solver.SetRelTol(1e-12);
        solver.SetAbsTol(1e-14);
        solver.SetMaxIter(100);
        solver.iterative_mode = true;
        solver.SetPrintLevel(std::getenv("TR_TEST_VERBOSE") ? 1 : 0);
        x = 0.0;
        mfem::Vector zero;
        solver.Mult(zero, x);
    }
};

double ResidualNorm(const mfem::Vector& x) {
    AtanSystem op;
    mfem::Vector r(2);
    op.Mult(x, r);
    return r.Norml2();
}

} // namespace

// Steps are rejected on the way, and the solver still reaches the root
TEST(trust_region, converges_after_rejected_steps) {
    Solve s(1e-12);
    EXPECT_TRUE(s.solver.GetConverged());
    EXPECT_NEAR(s.x(0), 1.0, 1e-10);
    EXPECT_NEAR(s.x(1), 1.5, 1e-10);
    // One evaluation at the start and one per accepted iteration, so any more are rejected trials
    EXPECT_GT(s.op->Evaluations(), s.solver.GetNumIterations() + 1);
}

// The minimum radius is reached right after the first (rejected) trial: the solver stops
// without converging, returns the starting point and its residual norm, while the operator's
// last evaluation was at the rejected trial point
TEST(trust_region, exit_after_rejected_step_returns_last_accepted) {
    Solve s(20.0);
    EXPECT_FALSE(s.solver.GetConverged());
    EXPECT_EQ(s.solver.GetNumIterations(), 0);
    EXPECT_EQ(s.x(0), 0.0);
    EXPECT_EQ(s.x(1), 0.0);
    EXPECT_DOUBLE_EQ(s.solver.GetFinalNorm(), ResidualNorm(s.x));
    mfem::Vector diff(s.op->LastEvaluated());
    diff -= s.x;
    EXPECT_GT(diff.Normlinf(), 1.0); // the last evaluation is the trial point, not the result
    EXPECT_GT(ResidualNorm(s.op->LastEvaluated()), ResidualNorm(s.x));
}
