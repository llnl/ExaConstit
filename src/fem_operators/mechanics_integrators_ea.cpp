/**
 * @file mechanics_integrators_ea.cpp
 * @brief ExaNLFIntegrator and ICExaNLFIntegrator: element assembly (EA) of the tangent
 * stiffness
 */

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"
#include "utilities/unified_logger.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

using exaconstit::kernel::ColumnMajorView;

// The element matrices of the gradient; the state x is not needed, since the tangent comes from
// the material models.
void ExaNLFIntegrator::AssembleGradEA(const mfem::Vector& /*x*/,
                                      const mfem::FiniteElementSpace& fes,
                                      mfem::Vector& emat) {
    AssembleEA(fes, emat);
}

namespace {

/**
 * @brief Add K_e = sum_q w_q det(J_q) B^T C B of every element to the EA matrices.
 *
 * @tparam TRIAL_CHUNK Largest number of trial nodes per thread
 * @tparam BBAR Add the B-bar terms (nbar is read only then)
 * @param nqpts Quadrature points per element
 * @param nelems Number of elements
 * @param nnodes Nodes per element
 * @param dshape Reference shape derivatives (nnodes, 3, nqpts)
 * @param jacobian Jacobians (3, 3, nqpts, nelems)
 * @param tangent 6x6 Voigt tangents (6, 6, nqpts, nelems)
 * @param weights Quadrature weights (nqpts)
 * @param nbar Element-averaged physical shape gradients (nnodes, 3, nelems) of the B-bar
 *        integrator, with BBAR; B-bar then replaces B
 * @param[in,out] ea_data EA matrices (ndofs, ndofs, nelems), ndofs = 3 nnodes, added to
 *
 * @details Each thread owns one test node a and a chunk of up to TRIAL_CHUNK trial nodes b. It
 * accumulates their 3x3 blocks over the quadrature points in local arrays, with
 * exaconstit::kernel::TestNodeTangent once per test node and point and AddTangentBlock once per
 * pair (see mechanics_integrators_kernels.hpp), then writes them once. Larger chunks share the
 * test node's work among more trial nodes; AssembleTangentEA chooses the chunk per backend.
 *
 * The block's entry (test component c, trial component d) is row i = a + nnodes c and column
 * j = b + nnodes d of K_e. MFEM's EA kernels (EAGradient::Mult, FillJAndData) read
 * ea_data(j, i, e), the trial index fastest; storing K_e that way makes MFEM apply K rather than
 * K^T, which matters because the material tangent is not symmetric. The thread index runs over
 * the trial chunks fastest, so that neighboring GPU threads write neighboring entries.
 *
 * As a template parameter, BBAR lets the standard kernel skip the B-bar shift terms, which
 * would be zero for it.
 */
template <int TRIAL_CHUNK, bool BBAR>
void AssembleTangentEAChunks(const int nqpts,
                             const int nelems,
                             const int nnodes,
                             const double* dshape,
                             const double* jacobian,
                             const double* tangent,
                             const double* weights,
                             const double* nbar,
                             double* ea_data) {
    const int ndofs = 3 * nnodes;
    const int nchunks = (nnodes + TRIAL_CHUNK - 1) / TRIAL_CHUNK;
    const auto DS = ColumnMajorView(dshape, nnodes, 3, nqpts);
    const auto J = ColumnMajorView(jacobian, 9, nqpts, nelems);
    const auto T = ColumnMajorView(tangent, 36, nqpts, nelems);
    const auto W = ColumnMajorView(weights, nqpts);
    const auto NBAR = ColumnMajorView(nbar, nnodes, 3, nelems);
    // K_e(i, j) at ea_data(j, i, e), see above
    auto EA = ColumnMajorView(ea_data, ndofs, ndofs, nelems);
    mfem::forall(nelems * nnodes * nchunks, [=] MFEM_HOST_DEVICE(int idx) {
        const int b_begin = (idx % nchunks) * TRIAL_CHUNK;
        const int a = (idx / nchunks) % nnodes;
        const int i_elems = idx / (nchunks * nnodes);
        const int nchunk_nodes = (nnodes - b_begin < TRIAL_CHUNK) ? nnodes - b_begin : TRIAL_CHUNK;
        // NBAR is captured here, outside the if constexpr blocks that use it (nvcc does not
        // allow an extended lambda to capture a variable there first)
        (void)NBAR;

        double blocks[TRIAL_CHUNK][3][3];
        for (int ib = 0; ib < nchunk_nodes; ib++) {
            for (int c = 0; c < 3; c++) {
                for (int d = 0; d < 3; d++) {
                    blocks[ib][c][d] = 0.0;
                }
            }
        }
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const auto dshape_q = mfem::Reshape(&DS(0, 0, j_qpts), nnodes, 3);
            double adj[3][3];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, j_qpts, i_elems), adj);
            double grad_a[3], shift_a[3] = {0.0, 0.0, 0.0};
            exaconstit::kernel::ScaledShapeGradient(a, dshape_q, adj, grad_a);
            if constexpr (BBAR) {
                exaconstit::kernel::BBarShift(
                    a, mfem::Reshape(&NBAR(0, 0, i_elems), nnodes, 3), detJ, grad_a, shift_a);
            }
            double node_tangent[3][6];
            exaconstit::kernel::TestNodeTangent<BBAR>(
                &T(0, j_qpts, i_elems), grad_a, shift_a, W(j_qpts) / detJ, node_tangent);
            for (int ib = 0; ib < nchunk_nodes; ib++) {
                const int b = b_begin + ib;
                double grad_b[3], shift_b[3] = {0.0, 0.0, 0.0};
                exaconstit::kernel::ScaledShapeGradient(b, dshape_q, adj, grad_b);
                if constexpr (BBAR) {
                    exaconstit::kernel::BBarShift(
                        b, mfem::Reshape(&NBAR(0, 0, i_elems), nnodes, 3), detJ, grad_b, shift_b);
                }
                exaconstit::kernel::AddTangentBlock<BBAR>(
                    node_tangent, grad_b, shift_b, blocks[ib]);
            }
        }
        for (int ib = 0; ib < nchunk_nodes; ib++) {
            const int b = b_begin + ib;
            for (int c = 0; c < 3; c++) {
                for (int d = 0; d < 3; d++) {
                    EA(b + nnodes * d, a + nnodes * c, i_elems) += blocks[ib][c][d];
                }
            }
        }
    });
}

/**
 * @brief AssembleTangentEAChunks with the trial chunk of the backend, and B-bar chosen by
 * whether @p nbar is given.
 *
 * @details Parameters as for AssembleTangentEAChunks. A thread computes the test node's
 * TestNodeTangent once per point for all of its trial nodes, so larger chunks repeat that work
 * less often:
 * - GPU backends (and MFEM's debug device): TRIAL_CHUNK_DEVICE trial nodes per thread, which
 *   keeps the blocks in registers and still leaves several threads per test node;
 * - CPU and OpenMP: TRIAL_CHUNK_HOST trial nodes per thread, all those of a hexahedron of order
 *   2 or lower (larger elements are split into several chunks).
 */
void AssembleTangentEA(const int nqpts,
                       const int nelems,
                       const int nnodes,
                       const double* dshape,
                       const double* jacobian,
                       const double* tangent,
                       const double* weights,
                       const double* nbar,
                       double* ea_data) {
    constexpr int TRIAL_CHUNK_DEVICE = 9;
    constexpr int TRIAL_CHUNK_HOST = 27;
    const bool device = mfem::Device::Allows(mfem::Backend::DEVICE_MASK);
    exaconstit::kernel::DispatchBool(nbar != nullptr, [&](auto bbar) {
        constexpr bool BBAR = decltype(bbar)::value;
        if (device) {
            AssembleTangentEAChunks<TRIAL_CHUNK_DEVICE, BBAR>(
                nqpts, nelems, nnodes, dshape, jacobian, tangent, weights, nbar, ea_data);
        } else {
            AssembleTangentEAChunks<TRIAL_CHUNK_HOST, BBAR>(
                nqpts, nelems, nnodes, dshape, jacobian, tangent, weights, nbar, ea_data);
        }
    });
}

} // namespace

// See AssembleTangentEAChunks; the B-bar integrator gets its terms through
// BBarShapeGradients().
void ExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes,
                                  mfem::Vector& emat,
                                  const bool add) {
    CALI_CXX_MARK_SCOPE("enlfi_assembleEA");
    if (!add) {
        emat = 0.0;
    }
    // AssemblePA, which comes first in a Newton iteration, has copied the Jacobians from the
    // mesh already; they are only copied here if they are not set up yet
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, false);
    AssembleTangentEA(nqpts,
                      nelems,
                      nnodes,
                      grad.Read(),
                      jacobian.Read(),
                      m_sim_state->GetQuadratureFunction("tangent_stiffness")->Read(),
                      ir->GetWeights().Read(),
                      BBarShapeGradients(),
                      emat.ReadWrite());
}

// The B-bar element matrices: the base class's AssembleEA once the element-averaged shape
// gradients that AssemblePA computes are there.
void ICExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes,
                                    mfem::Vector& emat,
                                    const bool add) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleEA");
    // Shape function derivatives and Jacobians (set up by AssemblePA already, normally)
    SetupGeometry(fes, false);
    if (elem_deriv_shapes.Size() != (nnodes * space_dims * nelems)) {
        this->AssemblePA(fes);
    }
    ExaNLFIntegrator::AssembleEA(fes, emat, add);
}
