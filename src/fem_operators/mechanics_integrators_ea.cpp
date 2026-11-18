// ExaNLFIntegrator and ICExaNLFIntegrator: element assembly (EA) of the tangent stiffness.

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/assembly_ops.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"
#include "utilities/unified_logger.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

#include "RAJA/RAJA.hpp"

#include <algorithm>
#include <iostream> // cerr
#include <math.h>   // log

/// Method defining element assembly.
/** The result of the element assembly is added and stored in the @a emat
 Vector. */
void ExaNLFIntegrator::AssembleGradEA(const mfem::Vector& /*x*/,
                                      const mfem::FiniteElementSpace& fes,
                                      mfem::Vector& emat) {
    AssembleEA(fes, emat);
}

namespace {

// -----------------------------------------------------------------------------
// AssembleTangentEA
//
// K_e = sum_q w_q det(J_q) B^T C B of every element. Each thread owns one test node a and
// a chunk of up to TRIAL_CHUNK trial nodes b, and accumulates their 3x3 blocks over the
// quadrature points in local arrays (exaconstit::kernel::TestNodeTangent once per test node
// and point, AddTangentBlock per pair), then writes them once:
// - on the host, TRIAL_CHUNK covers all trial nodes, so the test node's work is shared by
//   all of them;
// - on a GPU, TRIAL_CHUNK = 1 (one thread per pair) gives enough threads and keeps the
//   block in registers.
//
// The block's entry (test component c, trial component d) is row i = a + nnodes c and column
// j = b + nnodes d of K_e. MFEM's EA kernels (EAGradient::Mult, FillJAndData) read
// ea_data(j, i, e), the trial index fastest; storing K_e that way makes MFEM apply K rather than
// K^T, which matters because the material tangent is not symmetric. The thread index runs over
// the trial chunks fastest, so neighboring GPU threads write neighboring entries.
//
// Layouts: see mechanics_integrators_kernels.hpp.
// -----------------------------------------------------------------------------
template <int TRIAL_CHUNK>
void AssembleTangentEA(const int nqpts,
                       const int nelems,
                       const int nnodes,
                       const double* dshape,
                       const double* jacobian,
                       const double* tangent,
                       const double* weights,
                       double* ea_data) {
    const int ndofs = 3 * nnodes;
    const int nchunks = (nnodes + TRIAL_CHUNK - 1) / TRIAL_CHUNK;
    mfem::forall(nelems * nnodes * nchunks, [=] MFEM_HOST_DEVICE(int idx) {
        const int b_begin = (idx % nchunks) * TRIAL_CHUNK;
        const int a = (idx / nchunks) % nnodes;
        const int i_elems = idx / (nchunks * nnodes);
        const int nb = (nnodes - b_begin < TRIAL_CHUNK) ? nnodes - b_begin : TRIAL_CHUNK;

        double blocks[TRIAL_CHUNK][3][3];
        for (int ib = 0; ib < nb; ib++) {
            for (int c = 0; c < 3; c++) {
                for (int d = 0; d < 3; d++) {
                    blocks[ib][c][d] = 0.0;
                }
            }
        }
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const int qpt = j_qpts + nqpts * i_elems;
            const double* dshape_q = dshape + ndofs * j_qpts;
            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(jacobian + 9 * qpt, adj);
            double grad_a[3];
            exaconstit::kernel::ScaledShapeGradient(nnodes, a, dshape_q, adj, grad_a);
            double node_tangent[3][3][3];
            exaconstit::kernel::TestNodeTangent(
                tangent + 36 * qpt, grad_a, weights[j_qpts] / detJ, node_tangent);
            for (int ib = 0; ib < nb; ib++) {
                double grad_b[3];
                exaconstit::kernel::ScaledShapeGradient(
                    nnodes, b_begin + ib, dshape_q, adj, grad_b);
                exaconstit::kernel::AddTangentBlock(node_tangent, grad_b, blocks[ib]);
            }
        }
        double* ea_e = ea_data + static_cast<std::ptrdiff_t>(ndofs) * ndofs * i_elems;
        for (int ib = 0; ib < nb; ib++) {
            const int b = b_begin + ib;
            for (int c = 0; c < 3; c++) {
                for (int d = 0; d < 3; d++) {
                    ea_e[(b + nnodes * d) + ndofs * (a + nnodes * c)] += blocks[ib][c][d];
                }
            }
        }
    });
}

} // namespace

// See AssembleTangentEA.
void ExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes, mfem::Vector& emat) {
    CALI_CXX_MARK_SCOPE("enlfi_assembleEA");
    // AssemblePA, which comes first in a Newton iteration, has copied the Jacobians from the
    // mesh already; they are only copied here if they are not set up yet
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, false);
    const double* weights = ir->GetWeights().Read();
    const double* tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness")->Read();
    // GPU backends (and MFEM's debug device): one thread per node pair. CPU and OpenMP: 27
    // trial nodes per thread, all those of a hexahedron of order 2 or lower (larger elements
    // are split into several chunks).
    if (mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) {
        AssembleTangentEA<1>(nqpts,
                             nelems,
                             nnodes,
                             grad.Read(),
                             jacobian.Read(),
                             tangent,
                             weights,
                             emat.ReadWrite());
    } else {
        AssembleTangentEA<27>(nqpts,
                              nelems,
                              nnodes,
                              grad.Read(),
                              jacobian.Read(),
                              tangent,
                              weights,
                              emat.ReadWrite());
    }
}

/// Method defining element assembly.
/** The result of the element assembly is added and stored in the @a emat
    Vector. */
void ICExaNLFIntegrator::AssembleGradEA(const mfem::Vector& /*x*/,
                                        const mfem::FiniteElementSpace& fes,
                                        mfem::Vector& emat) {
    AssembleEA(fes, emat);
}

void ICExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes, mfem::Vector& emat) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleEA");
    // Shape function derivatives and Jacobians (set up by AssemblePA already, normally)
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, false);
    auto W = ir->GetWeights().Read();

    const int dim = 3;

    const int DIM2 = 2;
    const int DIM3 = 3;
    const int DIM4 = 4;

    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM2> perm2{{1, 0}};

    // bunch of helper RAJA views to make dealing with data easier down below in our kernel.

    // Our field variables that are inputs and outputs

    RAJA::Layout<DIM3> layout_egrads = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> elem_deriv_shapes_view(
        elem_deriv_shapes.Read(), layout_egrads);

    RAJA::Layout<DIM4> layout_tensor = RAJA::make_permuted_layout(
        {{2 * dim, 2 * dim, nqpts, nelems}}, perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> K(
        m_sim_state->GetQuadratureFunction("tangent_stiffness")->Read(), layout_tensor);

    // Our field variables that are inputs and outputs
    // E(test, trial, elem) is written below, but MFEM's EA kernels (EAGradient::Mult,
    // FillJAndData) read ea_data(trial, test, elem) with the first index fastest. Storing E
    // with the second index fastest makes MFEM apply K rather than K^T, which matters
    // because the material tangent is not symmetric.
    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout(
        {{nnodes * dim, nnodes * dim, nelems}}, std::array<RAJA::idx_t, DIM3>{{2, 0, 1}});
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 1>> E(emat.ReadWrite(), layout_field);

    RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                 perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jacobian.Read(),
                                                                        layout_jacob);

    RAJA::Layout<DIM2> layout_adj = RAJA::make_permuted_layout({{dim, dim}}, perm2);

    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    const double i3 = 1.0 / 3.0;
    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;
    // This loop we'll want to parallelize the rest are all serial for now.
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        double adj[dim_ * dim_];
        double c_detJ;
        double idetJ;
        // So, we're going to say this view is constant however we're going to mutate the values
        // only in that one scoped section for the quadrature points.
        RAJA::View<const double, RAJA::Layout<DIM2, RAJA::Index_type, 0>> A(&adj[0], layout_adj);
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            // adj(J) and det(J) at this quadrature point
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
            idetJ = 1.0 / detJ;
            c_detJ = detJ * W[j_qpts];
            for (int knds = 0; knds < nnodes_; knds++) {
                const double bx = idetJ *
                                  (Gt(knds, 0, j_qpts) * A(0, 0) + Gt(knds, 1, j_qpts) * A(0, 1) +
                                   Gt(knds, 2, j_qpts) * A(0, 2));

                const double by = idetJ *
                                  (Gt(knds, 0, j_qpts) * A(1, 0) + Gt(knds, 1, j_qpts) * A(1, 1) +
                                   Gt(knds, 2, j_qpts) * A(1, 2));

                const double bz = idetJ *
                                  (Gt(knds, 0, j_qpts) * A(2, 0) + Gt(knds, 1, j_qpts) * A(2, 1) +
                                   Gt(knds, 2, j_qpts) * A(2, 2));
                const double b4 = i3 * (elem_deriv_shapes_view(knds, 0, i_elems) - bx);
                const double b5 = b4 + bx;
                const double b6 = i3 * (elem_deriv_shapes_view(knds, 1, i_elems) - by);
                const double b7 = b6 + by;
                const double b8 = i3 * (elem_deriv_shapes_view(knds, 2, i_elems) - bz);
                const double b9 = b8 + bz;

                const double k11w = c_detJ *
                                    (b4 * K(1, 1, j_qpts, i_elems) + b4 * K(1, 2, j_qpts, i_elems) +
                                     b5 * K(1, 0, j_qpts, i_elems) + by * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 4, j_qpts, i_elems) + b4 * K(2, 1, j_qpts, i_elems) +
                                     b4 * K(2, 2, j_qpts, i_elems) + b5 * K(2, 0, j_qpts, i_elems) +
                                     by * K(2, 5, j_qpts, i_elems) + bz * K(2, 4, j_qpts, i_elems));

                const double k11x = c_detJ *
                                    (b4 * K(0, 1, j_qpts, i_elems) + b4 * K(0, 2, j_qpts, i_elems) +
                                     b5 * K(0, 0, j_qpts, i_elems) + by * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 4, j_qpts, i_elems));

                const double k11y = c_detJ *
                                    (b4 * K(5, 1, j_qpts, i_elems) + b4 * K(5, 2, j_qpts, i_elems) +
                                     b5 * K(5, 0, j_qpts, i_elems) + by * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 4, j_qpts, i_elems));

                const double k11z = c_detJ *
                                    (b4 * K(4, 1, j_qpts, i_elems) + b4 * K(4, 2, j_qpts, i_elems) +
                                     b5 * K(4, 0, j_qpts, i_elems) + by * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 4, j_qpts, i_elems));

                const double k12w = c_detJ *
                                    (b6 * K(1, 0, j_qpts, i_elems) + b6 * K(1, 2, j_qpts, i_elems) +
                                     b7 * K(1, 1, j_qpts, i_elems) + bx * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 3, j_qpts, i_elems) + b6 * K(2, 0, j_qpts, i_elems) +
                                     b6 * K(2, 2, j_qpts, i_elems) + b7 * K(2, 1, j_qpts, i_elems) +
                                     bx * K(2, 5, j_qpts, i_elems) + bz * K(2, 3, j_qpts, i_elems));

                const double k12x = c_detJ *
                                    (b6 * K(0, 0, j_qpts, i_elems) + b6 * K(0, 2, j_qpts, i_elems) +
                                     b7 * K(0, 1, j_qpts, i_elems) + bx * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 3, j_qpts, i_elems));

                const double k12y = c_detJ *
                                    (b6 * K(5, 0, j_qpts, i_elems) + b6 * K(5, 2, j_qpts, i_elems) +
                                     b7 * K(5, 1, j_qpts, i_elems) + bx * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 3, j_qpts, i_elems));

                const double k12z = c_detJ *
                                    (b6 * K(4, 0, j_qpts, i_elems) + b6 * K(4, 2, j_qpts, i_elems) +
                                     b7 * K(4, 1, j_qpts, i_elems) + bx * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 3, j_qpts, i_elems));

                const double k13w = c_detJ *
                                    (b8 * K(1, 0, j_qpts, i_elems) + b8 * K(1, 1, j_qpts, i_elems) +
                                     b9 * K(1, 2, j_qpts, i_elems) + bx * K(1, 4, j_qpts, i_elems) +
                                     by * K(1, 3, j_qpts, i_elems) + b8 * K(2, 0, j_qpts, i_elems) +
                                     b8 * K(2, 1, j_qpts, i_elems) + b9 * K(2, 2, j_qpts, i_elems) +
                                     bx * K(2, 4, j_qpts, i_elems) + by * K(2, 3, j_qpts, i_elems));

                const double k13x = c_detJ *
                                    (b8 * K(0, 0, j_qpts, i_elems) + b8 * K(0, 1, j_qpts, i_elems) +
                                     b9 * K(0, 2, j_qpts, i_elems) + bx * K(0, 4, j_qpts, i_elems) +
                                     by * K(0, 3, j_qpts, i_elems));

                const double k13y = c_detJ *
                                    (b8 * K(5, 0, j_qpts, i_elems) + b8 * K(5, 1, j_qpts, i_elems) +
                                     b9 * K(5, 2, j_qpts, i_elems) + bx * K(5, 4, j_qpts, i_elems) +
                                     by * K(5, 3, j_qpts, i_elems));

                const double k13z = c_detJ *
                                    (b8 * K(4, 0, j_qpts, i_elems) + b8 * K(4, 1, j_qpts, i_elems) +
                                     b9 * K(4, 2, j_qpts, i_elems) + bx * K(4, 4, j_qpts, i_elems) +
                                     by * K(4, 3, j_qpts, i_elems));

                const double k21w = c_detJ *
                                    (b4 * K(0, 1, j_qpts, i_elems) + b4 * K(0, 2, j_qpts, i_elems) +
                                     b5 * K(0, 0, j_qpts, i_elems) + by * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 4, j_qpts, i_elems) + b4 * K(2, 1, j_qpts, i_elems) +
                                     b4 * K(2, 2, j_qpts, i_elems) + b5 * K(2, 0, j_qpts, i_elems) +
                                     by * K(2, 5, j_qpts, i_elems) + bz * K(2, 4, j_qpts, i_elems));

                const double k21x = c_detJ *
                                    (b4 * K(1, 1, j_qpts, i_elems) + b4 * K(1, 2, j_qpts, i_elems) +
                                     b5 * K(1, 0, j_qpts, i_elems) + by * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 4, j_qpts, i_elems));

                const double k21y = c_detJ *
                                    (b4 * K(5, 1, j_qpts, i_elems) + b4 * K(5, 2, j_qpts, i_elems) +
                                     b5 * K(5, 0, j_qpts, i_elems) + by * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 4, j_qpts, i_elems));

                const double k21z = c_detJ *
                                    (b4 * K(3, 1, j_qpts, i_elems) + b4 * K(3, 2, j_qpts, i_elems) +
                                     b5 * K(3, 0, j_qpts, i_elems) + by * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 4, j_qpts, i_elems));

                const double k22w = c_detJ *
                                    (b6 * K(0, 0, j_qpts, i_elems) + b6 * K(0, 2, j_qpts, i_elems) +
                                     b7 * K(0, 1, j_qpts, i_elems) + bx * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 3, j_qpts, i_elems) + b6 * K(2, 0, j_qpts, i_elems) +
                                     b6 * K(2, 2, j_qpts, i_elems) + b7 * K(2, 1, j_qpts, i_elems) +
                                     bx * K(2, 5, j_qpts, i_elems) + bz * K(2, 3, j_qpts, i_elems));

                const double k22x = c_detJ *
                                    (b6 * K(1, 0, j_qpts, i_elems) + b6 * K(1, 2, j_qpts, i_elems) +
                                     b7 * K(1, 1, j_qpts, i_elems) + bx * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 3, j_qpts, i_elems));

                const double k22y = c_detJ *
                                    (b6 * K(5, 0, j_qpts, i_elems) + b6 * K(5, 2, j_qpts, i_elems) +
                                     b7 * K(5, 1, j_qpts, i_elems) + bx * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 3, j_qpts, i_elems));

                const double k22z = c_detJ *
                                    (b6 * K(3, 0, j_qpts, i_elems) + b6 * K(3, 2, j_qpts, i_elems) +
                                     b7 * K(3, 1, j_qpts, i_elems) + bx * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 3, j_qpts, i_elems));

                const double k23w = c_detJ *
                                    (b8 * K(0, 0, j_qpts, i_elems) + b8 * K(0, 1, j_qpts, i_elems) +
                                     b9 * K(0, 2, j_qpts, i_elems) + bx * K(0, 4, j_qpts, i_elems) +
                                     by * K(0, 3, j_qpts, i_elems) + b8 * K(2, 0, j_qpts, i_elems) +
                                     b8 * K(2, 1, j_qpts, i_elems) + b9 * K(2, 2, j_qpts, i_elems) +
                                     bx * K(2, 4, j_qpts, i_elems) + by * K(2, 3, j_qpts, i_elems));

                const double k23x = c_detJ *
                                    (b8 * K(1, 0, j_qpts, i_elems) + b8 * K(1, 1, j_qpts, i_elems) +
                                     b9 * K(1, 2, j_qpts, i_elems) + bx * K(1, 4, j_qpts, i_elems) +
                                     by * K(1, 3, j_qpts, i_elems));

                const double k23y = c_detJ *
                                    (b8 * K(5, 0, j_qpts, i_elems) + b8 * K(5, 1, j_qpts, i_elems) +
                                     b9 * K(5, 2, j_qpts, i_elems) + bx * K(5, 4, j_qpts, i_elems) +
                                     by * K(5, 3, j_qpts, i_elems));

                const double k23z = c_detJ *
                                    (b8 * K(3, 0, j_qpts, i_elems) + b8 * K(3, 1, j_qpts, i_elems) +
                                     b9 * K(3, 2, j_qpts, i_elems) + bx * K(3, 4, j_qpts, i_elems) +
                                     by * K(3, 3, j_qpts, i_elems));

                const double k31w = c_detJ *
                                    (b4 * K(0, 1, j_qpts, i_elems) + b4 * K(0, 2, j_qpts, i_elems) +
                                     b5 * K(0, 0, j_qpts, i_elems) + by * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 4, j_qpts, i_elems) + b4 * K(1, 1, j_qpts, i_elems) +
                                     b4 * K(1, 2, j_qpts, i_elems) + b5 * K(1, 0, j_qpts, i_elems) +
                                     by * K(1, 5, j_qpts, i_elems) + bz * K(1, 4, j_qpts, i_elems));

                const double k31x = c_detJ *
                                    (b4 * K(2, 1, j_qpts, i_elems) + b4 * K(2, 2, j_qpts, i_elems) +
                                     b5 * K(2, 0, j_qpts, i_elems) + by * K(2, 5, j_qpts, i_elems) +
                                     bz * K(2, 4, j_qpts, i_elems));

                const double k31y = c_detJ *
                                    (b4 * K(4, 1, j_qpts, i_elems) + b4 * K(4, 2, j_qpts, i_elems) +
                                     b5 * K(4, 0, j_qpts, i_elems) + by * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 4, j_qpts, i_elems));

                const double k31z = c_detJ *
                                    (b4 * K(3, 1, j_qpts, i_elems) + b4 * K(3, 2, j_qpts, i_elems) +
                                     b5 * K(3, 0, j_qpts, i_elems) + by * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 4, j_qpts, i_elems));

                const double k32w = c_detJ *
                                    (b6 * K(0, 0, j_qpts, i_elems) + b6 * K(0, 2, j_qpts, i_elems) +
                                     b7 * K(0, 1, j_qpts, i_elems) + bx * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 3, j_qpts, i_elems) + b6 * K(1, 0, j_qpts, i_elems) +
                                     b6 * K(1, 2, j_qpts, i_elems) + b7 * K(1, 1, j_qpts, i_elems) +
                                     bx * K(1, 5, j_qpts, i_elems) + bz * K(1, 3, j_qpts, i_elems));

                const double k32x = c_detJ *
                                    (b6 * K(2, 0, j_qpts, i_elems) + b6 * K(2, 2, j_qpts, i_elems) +
                                     b7 * K(2, 1, j_qpts, i_elems) + bx * K(2, 5, j_qpts, i_elems) +
                                     bz * K(2, 3, j_qpts, i_elems));

                const double k32y = c_detJ *
                                    (b6 * K(4, 0, j_qpts, i_elems) + b6 * K(4, 2, j_qpts, i_elems) +
                                     b7 * K(4, 1, j_qpts, i_elems) + bx * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 3, j_qpts, i_elems));

                const double k32z = c_detJ *
                                    (b6 * K(3, 0, j_qpts, i_elems) + b6 * K(3, 2, j_qpts, i_elems) +
                                     b7 * K(3, 1, j_qpts, i_elems) + bx * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 3, j_qpts, i_elems));

                const double k33w = c_detJ *
                                    (b8 * K(0, 0, j_qpts, i_elems) + b8 * K(0, 1, j_qpts, i_elems) +
                                     b9 * K(0, 2, j_qpts, i_elems) + bx * K(0, 4, j_qpts, i_elems) +
                                     by * K(0, 3, j_qpts, i_elems) + b8 * K(1, 0, j_qpts, i_elems) +
                                     b8 * K(1, 1, j_qpts, i_elems) + b9 * K(1, 2, j_qpts, i_elems) +
                                     bx * K(1, 4, j_qpts, i_elems) + by * K(1, 3, j_qpts, i_elems));

                const double k33x = c_detJ *
                                    (b8 * K(2, 0, j_qpts, i_elems) + b8 * K(2, 1, j_qpts, i_elems) +
                                     b9 * K(2, 2, j_qpts, i_elems) + bx * K(2, 4, j_qpts, i_elems) +
                                     by * K(2, 3, j_qpts, i_elems));

                const double k33y = c_detJ *
                                    (b8 * K(4, 0, j_qpts, i_elems) + b8 * K(4, 1, j_qpts, i_elems) +
                                     b9 * K(4, 2, j_qpts, i_elems) + bx * K(4, 4, j_qpts, i_elems) +
                                     by * K(4, 3, j_qpts, i_elems));

                const double k33z = c_detJ *
                                    (b8 * K(3, 0, j_qpts, i_elems) + b8 * K(3, 1, j_qpts, i_elems) +
                                     b9 * K(3, 2, j_qpts, i_elems) + bx * K(3, 4, j_qpts, i_elems) +
                                     by * K(3, 3, j_qpts, i_elems));

                for (int lnds = 0; lnds < nnodes_; lnds++) {
                    const double gx = idetJ * (Gt(lnds, 0, j_qpts) * A(0, 0) +
                                               Gt(lnds, 1, j_qpts) * A(0, 1) +
                                               Gt(lnds, 2, j_qpts) * A(0, 2));

                    const double gy = idetJ * (Gt(lnds, 0, j_qpts) * A(1, 0) +
                                               Gt(lnds, 1, j_qpts) * A(1, 1) +
                                               Gt(lnds, 2, j_qpts) * A(1, 2));

                    const double gz = idetJ * (Gt(lnds, 0, j_qpts) * A(2, 0) +
                                               Gt(lnds, 1, j_qpts) * A(2, 1) +
                                               Gt(lnds, 2, j_qpts) * A(2, 2));

                    const double g4 = i3 * (elem_deriv_shapes_view(lnds, 0, i_elems) - gx);
                    const double g5 = g4 + gx;
                    const double g6 = i3 * (elem_deriv_shapes_view(lnds, 1, i_elems) - gy);
                    const double g7 = g6 + gy;
                    const double g8 = i3 * (elem_deriv_shapes_view(lnds, 2, i_elems) - gz);
                    const double g9 = g8 + gz;

                    E(lnds, knds, i_elems) += g4 * k11w + g5 * k11x + gy * k11y + gz * k11z;
                    E(lnds, knds + nnodes_, i_elems) += g4 * k12w + g5 * k12x + gy * k12y +
                                                        gz * k12z;
                    E(lnds, knds + 2 * nnodes_, i_elems) += g4 * k13w + g5 * k13x + gy * k13y +
                                                            gz * k13z;

                    E(lnds + nnodes_, knds, i_elems) += g6 * k21w + g7 * k21x + gx * k21y +
                                                        gz * k21z;
                    E(lnds + nnodes_, knds + nnodes_, i_elems) += g6 * k22w + g7 * k22x +
                                                                  gx * k22y + gz * k22z;
                    E(lnds + nnodes_, knds + 2 * nnodes_, i_elems) += g6 * k23w + g7 * k23x +
                                                                      gx * k23y + gz * k23z;

                    E(lnds + 2 * nnodes_, knds, i_elems) += g8 * k31w + g9 * k31x + gx * k31y +
                                                            gy * k31z;
                    E(lnds + 2 * nnodes_, knds + nnodes_, i_elems) += g8 * k32w + g9 * k32x +
                                                                      gx * k32y + gy * k32z;
                    E(lnds + 2 * nnodes_, knds + 2 * nnodes_, i_elems) += g8 * k33w + g9 * k33x +
                                                                          gx * k33y + gy * k33z;
                }
            }
        }
    });
}
