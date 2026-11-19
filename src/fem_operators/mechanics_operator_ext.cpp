
#include "fem_operators/mechanics_operator_ext.hpp"

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "fem_operators/mechanics_operator.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

#include "RAJA/RAJA.hpp"

MechOperatorJacobiSmoother::MechOperatorJacobiSmoother(const mfem::Vector& d,
                                                       const mfem::Array<int>& ess_tdofs,
                                                       const double dmpng)
    : mfem::Solver(d.Size()), ndofs(d.Size()), dinv(ndofs), damping(dmpng),
      ess_tdof_list(ess_tdofs), residual(ndofs) {
    Setup(d);
}

void MechOperatorJacobiSmoother::Setup(const mfem::Vector& diag) {
    m_use_blocks = false;
    residual.UseDevice(true);
    dinv.UseDevice(true);
    const double delta = damping;
    auto D = diag.Read();
    auto DI = dinv.Write();
    mfem::forall(ndofs, [=] MFEM_HOST_DEVICE(int i) {
        DI[i] = delta / D[i];
    });
    auto I = ess_tdof_list.Read();
    mfem::forall(ess_tdof_list.Size(), [=] MFEM_HOST_DEVICE(int i) {
        DI[I[i]] = delta;
    });
}

void MechOperatorJacobiSmoother::SetupBlocks(const mfem::Vector& shifted, const bool byvdim) {
    MFEM_VERIFY(ndofs % 3 == 0, "block Jacobi needs a 3D vector space");
    using exaconstit::kernel::ColumnMajorView;
    m_use_blocks = true;
    m_blocks_byvdim = byvdim;
    const int nnodes = ndofs / 3;
    const double delta = damping;
    m_binv.SetSize(9 * nnodes, mfem::Device::GetMemoryType());
    m_binv.UseDevice(true);
    // Essential true dofs marked 1
    m_ess_mark.SetSize(ndofs);
    m_ess_mark.UseDevice(true);
    {
        auto mark = ColumnMajorView(m_ess_mark.Write(), ndofs);
        const auto ess = ColumnMajorView(ess_tdof_list.Read(), ess_tdof_list.Size());
        mfem::forall(ndofs, [=] MFEM_HOST_DEVICE(int i) {
            mark(i) = 0;
        });
        mfem::forall(ess_tdof_list.Size(), [=] MFEM_HOST_DEVICE(int i) {
            mark(ess(i)) = 1;
        });
    }
    // True-dof vectors as (node, component) with the space's ordering: (nnodes, 3) by nodes,
    // (3, nnodes) by vdim; shifted holds three of them
    const auto shifted_nodes = ColumnMajorView(shifted.Read(), nnodes, 3, 3);
    const auto shifted_vdim = ColumnMajorView(shifted.Read(), 3, nnodes, 3);
    const auto mark_nodes = ColumnMajorView(m_ess_mark.Read(), nnodes, 3);
    const auto mark_vdim = ColumnMajorView(m_ess_mark.Read(), 3, nnodes);
    auto binv = ColumnMajorView(m_binv.Write(), 3, 3, nnodes);
    mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int i) {
        // B(c, d) is entry c of shifted diagonal (d - c) mod 3
        double b[3][3];
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                const int sft = (d - c + 3) % 3;
                b[c][d] = byvdim ? shifted_vdim(c, i, sft) : shifted_nodes(i, c, sft);
            }
        }
        // Essential dofs: identity row and column
        for (int c = 0; c < 3; c++) {
            if (byvdim ? mark_vdim(c, i) : mark_nodes(i, c)) {
                for (int d = 0; d < 3; d++) {
                    b[c][d] = 0.0;
                    b[d][c] = 0.0;
                }
                b[c][c] = 1.0;
            }
        }
        // Inverse by the adjugate (adj[3 m + k] = adj(b)(m, k)), scaled by the damping
        double bt[9], adj[9];
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                bt[c + 3 * d] = b[c][d]; // column-major, as Adjugate3D reads it
            }
        }
        const double scale = delta / exaconstit::kernel::Adjugate3D(bt, adj);
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                binv(c, d, i) = scale * adj[3 * c + d];
            }
        }
    });
}

void MechOperatorJacobiSmoother::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    MFEM_ASSERT(x.Size() == ndofs, "invalid input vector");
    MFEM_ASSERT(y.Size() == ndofs, "invalid output vector");

    // Iterative mode: y += M^-1 (x - A y). Otherwise y = M^-1 x in one pass (no copy of x and
    // no zeroing of y first)
    const bool iterative = iterative_mode && oper;
    if (iterative) {
        oper->Mult(y, residual);         // r = A y
        subtract(x, residual, residual); // r = x - A y
    }
    const mfem::Vector& r_vec = iterative ? residual : x;
    y.UseDevice(true);
    if (m_use_blocks) {
        using exaconstit::kernel::ColumnMajorView;
        const int nnodes = ndofs / 3;
        const bool byvdim = m_blocks_byvdim;
        const auto binv = ColumnMajorView(m_binv.Read(), 3, 3, nnodes);
        const auto r_nodes = ColumnMajorView(r_vec.Read(), nnodes, 3);
        const auto r_vdim = ColumnMajorView(r_vec.Read(), 3, nnodes);
        double* y_data = iterative ? y.ReadWrite() : y.Write();
        auto y_nodes = ColumnMajorView(y_data, nnodes, 3);
        auto y_vdim = ColumnMajorView(y_data, 3, nnodes);
        mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int i) {
            double r[3];
            for (int d = 0; d < 3; d++) {
                r[d] = byvdim ? r_vdim(d, i) : r_nodes(i, d);
            }
            for (int c = 0; c < 3; c++) {
                const double v = binv(c, 0, i) * r[0] + binv(c, 1, i) * r[1] + binv(c, 2, i) * r[2];
                double& y_c = byvdim ? y_vdim(c, i) : y_nodes(i, c);
                y_c = iterative ? y_c + v : v;
            }
        });
        return;
    }
    using exaconstit::kernel::ColumnMajorView;
    const auto dinv_view = ColumnMajorView(dinv.Read(), ndofs);
    const auto r_view = ColumnMajorView(r_vec.Read(), ndofs);
    auto y_view = ColumnMajorView(iterative ? y.ReadWrite() : y.Write(), ndofs);
    mfem::forall(ndofs, [=] MFEM_HOST_DEVICE(int i) {
        const double v = dinv_view(i) * r_view(i);
        y_view(i) = iterative ? y_view(i) + v : v;
    });
}
