#include "periodic_bcs/periodic_warm_start.hpp"

#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"

namespace exaconstit::periodic {

void SolvePeriodicWarmStart(PeriodicConstraints& constraints,
                            const mfem::Operator& K_e,
                            const mfem::Vector& force,
                            const mfem::Vector& v_target,
                            const mfem::Vector& g,
                            mfem::Vector& lambda,
                            mfem::Vector& dv,
                            const LinearSolve& solve) {
    CALI_CXX_MARK_SCOPE("periodic_warm_start");
    mfem::HypreParMatrix& C_e = constraints.GetJacobianBlock();
    const int num_v = C_e.Width(), num_lambda = C_e.Height();
    MFEM_VERIFY(force.Size() == num_v && v_target.Size() == num_v && g.Size() == num_lambda &&
                    lambda.Size() == num_lambda,
                "SolvePeriodicWarmStart: vector sizes do not match the constraint");
    SaddlePointJacobian J(constraints);
    J.SetVelocityBlock(K_e);

    // Force block: R + K_full deltaF + C_e^T lambda
    mfem::Vector force_block(num_v);
    force_block.UseDevice(true);
    force_block = force;
    C_e.MultTranspose(1.0, lambda, 1.0, force_block);
    // Constraint block: C (v_prev + deltaF) - g, the residual at the new essential values
    mfem::Vector constraint_block(num_lambda);
    constraint_block.UseDevice(true);
    constraints.Mult(v_target, constraint_block);
    constraint_block -= g;

    mfem::Vector rhs(num_v + num_lambda), sol(num_v + num_lambda), dlambda(num_lambda);
    for (mfem::Vector* w : {&rhs, &sol, &dlambda}) {
        w->UseDevice(true);
    }
    CopyIntoBlock(rhs, 0, force_block);
    CopyIntoBlock(rhs, num_v, constraint_block);
    sol = 0.0;
    solve(J, rhs, sol);
    dv.SetSize(num_v);
    dv.UseDevice(true);
    CopyFromBlock(sol, 0, dv);
    CopyFromBlock(sol, num_v, dlambda);
    lambda.Add(-1.0, dlambda);
}

} // namespace exaconstit::periodic
