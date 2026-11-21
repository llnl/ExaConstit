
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

void MechOperatorJacobiSmoother::SetupBlocks(const mfem::Vector& node_blocks, const bool by_vdim) {
    MFEM_VERIFY(ndofs % 3 == 0, "block Jacobi needs a 3D vector space");
    using exaconstit::kernel::ColumnMajorView;
    m_use_blocks = true;
    m_by_vdim = by_vdim;
    const int nnodes = ndofs / 3;
    const double delta = damping;
    m_block_inverses.SetSize(9 * nnodes, mfem::Device::GetMemoryType());
    m_block_inverses.UseDevice(true);
    // Mark the essential true dofs. They are rebuilt at every call, which is cheap next to the
    // block inverses, so that a change of the essential dofs needs no extra bookkeeping.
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
    // A true-dof vector seen as (node, component): (nnodes, 3) when ordered by nodes, (3, nnodes)
    // when ordered by vdim. node_blocks holds three such vectors, so its views have the shift
    // as their last index.
    const auto blocks_nodes = ColumnMajorView(node_blocks.Read(), nnodes, 3, 3);
    const auto blocks_vdim = ColumnMajorView(node_blocks.Read(), 3, nnodes, 3);
    const auto mark_nodes = ColumnMajorView(m_ess_mark.Read(), nnodes, 3);
    const auto mark_vdim = ColumnMajorView(m_ess_mark.Read(), 3, nnodes);
    auto block_inverses = ColumnMajorView(m_block_inverses.Write(), 3, 3, nnodes);
    mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int i) {
        // Entry (c, d) of the block is entry c of shifted diagonal (d - c) mod 3
        double b[3][3];
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                const int shift = (d - c + 3) % 3;
                b[c][d] = by_vdim ? blocks_vdim(c, i, shift) : blocks_nodes(i, c, shift);
            }
        }
        // Essential dofs: identity row and column
        for (int c = 0; c < 3; c++) {
            if (by_vdim ? mark_vdim(c, i) : mark_nodes(i, c)) {
                for (int d = 0; d < 3; d++) {
                    b[c][d] = 0.0;
                    b[d][c] = 0.0;
                }
                b[c][c] = 1.0;
            }
        }
        // B^-1 = adj(B) / det(B), scaled by the damping. Adjugate3D reads B column-major and
        // returns det(B).
        double b_column_major[9], adj[3][3];
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                b_column_major[c + 3 * d] = b[c][d];
            }
        }
        const double scale = delta / exaconstit::kernel::Adjugate3D(b_column_major, adj);
        for (int c = 0; c < 3; c++) {
            for (int d = 0; d < 3; d++) {
                block_inverses(c, d, i) = scale * adj[c][d];
            }
        }
    });
}

void MechOperatorJacobiSmoother::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    MFEM_ASSERT(x.Size() == ndofs, "invalid input vector");
    MFEM_ASSERT(y.Size() == ndofs, "invalid output vector");
    using exaconstit::kernel::ColumnMajorView;

    // Iterative mode: y += M^-1 (x - A y). Direct mode: y = M^-1 x.
    const bool iterative = iterative_mode && oper;
    if (iterative) {
        oper->Mult(y, residual);         // r = A y
        subtract(x, residual, residual); // r = x - A y
    }
    const mfem::Vector& r_vec = iterative ? residual : x;
    y.UseDevice(true);
    if (m_use_blocks) {
        const int nnodes = ndofs / 3;
        const bool by_vdim = m_by_vdim;
        const auto block_inverses = ColumnMajorView(m_block_inverses.Read(), 3, 3, nnodes);
        const auto r_nodes = ColumnMajorView(r_vec.Read(), nnodes, 3);
        const auto r_vdim = ColumnMajorView(r_vec.Read(), 3, nnodes);
        double* y_data = iterative ? y.ReadWrite() : y.Write();
        auto y_nodes = ColumnMajorView(y_data, nnodes, 3);
        auto y_vdim = ColumnMajorView(y_data, 3, nnodes);
        mfem::forall(nnodes, [=] MFEM_HOST_DEVICE(int i) {
            double r[3];
            for (int d = 0; d < 3; d++) {
                r[d] = by_vdim ? r_vdim(d, i) : r_nodes(i, d);
            }
            for (int c = 0; c < 3; c++) {
                const double correction = block_inverses(c, 0, i) * r[0] +
                                          block_inverses(c, 1, i) * r[1] +
                                          block_inverses(c, 2, i) * r[2];
                double& y_c = by_vdim ? y_vdim(c, i) : y_nodes(i, c);
                y_c = iterative ? y_c + correction : correction;
            }
        });
        return;
    }
    const auto dinv_view = ColumnMajorView(dinv.Read(), ndofs);
    const auto r_view = ColumnMajorView(r_vec.Read(), ndofs);
    auto y_view = ColumnMajorView(iterative ? y.ReadWrite() : y.Write(), ndofs);
    mfem::forall(ndofs, [=] MFEM_HOST_DEVICE(int i) {
        const double correction = dinv_view(i) * r_view(i);
        y_view(i) = iterative ? y_view(i) + correction : correction;
    });
}
