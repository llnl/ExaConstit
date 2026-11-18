// ExaNLFIntegrator and ICExaNLFIntegrator: element assembly (EA) of the tangent stiffness.

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"
#include "utilities/unified_logger.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

#include <cstddef>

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
// K_e = sum_q w_q det(J_q) B^T C B of every element, or the B-bar K_e with B̄ in place of B
// when nbar (the element-averaged shape gradients of ICExaNLFIntegrator) is given. Each
// thread owns one test node a and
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
    mfem::forall(nelems * nnodes * nchunks, [=] MFEM_HOST_DEVICE(int idx) {
        const int b_begin = (idx % nchunks) * TRIAL_CHUNK;
        const int a = (idx / nchunks) % nnodes;
        const int i_elems = idx / (nchunks * nnodes);
        const int nb = (nnodes - b_begin < TRIAL_CHUNK) ? nnodes - b_begin : TRIAL_CHUNK;
        const double* nbar_e = nbar ? nbar + 3 * nnodes * i_elems : nullptr;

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
            double grad_a[3], shift_a[3];
            exaconstit::kernel::ScaledShapeGradient(nnodes, a, dshape_q, adj, grad_a);
            exaconstit::kernel::BBarShift(nnodes, a, nbar_e, detJ, grad_a, shift_a);
            double node_tangent[3][6];
            exaconstit::kernel::TestNodeTangent(
                tangent + 36 * qpt, grad_a, shift_a, weights[j_qpts] / detJ, node_tangent);
            for (int ib = 0; ib < nb; ib++) {
                double grad_b[3], shift_b[3];
                exaconstit::kernel::ScaledShapeGradient(
                    nnodes, b_begin + ib, dshape_q, adj, grad_b);
                exaconstit::kernel::BBarShift(nnodes, b_begin + ib, nbar_e, detJ, grad_b, shift_b);
                exaconstit::kernel::AddTangentBlock(node_tangent, grad_b, shift_b, blocks[ib]);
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

// AssembleTangentEAChunks with the trial chunk of the backend. GPU backends (and MFEM's debug
// device): one thread per node pair. CPU and OpenMP: 27 trial nodes per thread, all those of a
// hexahedron of order 2 or lower (larger elements are split into several chunks).
void AssembleTangentEA(const int nqpts,
                       const int nelems,
                       const int nnodes,
                       const double* dshape,
                       const double* jacobian,
                       const double* tangent,
                       const double* weights,
                       const double* nbar,
                       double* ea_data) {
    if (mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) {
        AssembleTangentEAChunks<1>(
            nqpts, nelems, nnodes, dshape, jacobian, tangent, weights, nbar, ea_data);
    } else {
        AssembleTangentEAChunks<27>(
            nqpts, nelems, nnodes, dshape, jacobian, tangent, weights, nbar, ea_data);
    }
}

} // namespace

// See AssembleTangentEAChunks.
void ExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes, mfem::Vector& emat) {
    CALI_CXX_MARK_SCOPE("enlfi_assembleEA");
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
                      nullptr,
                      emat.ReadWrite());
}

/// Method defining element assembly.
/** The result of the element assembly is added and stored in the @a emat
    Vector. */
void ICExaNLFIntegrator::AssembleGradEA(const mfem::Vector& /*x*/,
                                        const mfem::FiniteElementSpace& fes,
                                        mfem::Vector& emat) {
    AssembleEA(fes, emat);
}

// The B-bar K_e of AssembleTangentEAChunks, with the element-averaged shape gradients that
// AssemblePA computes.
void ICExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes, mfem::Vector& emat) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleEA");
    // Shape function derivatives and Jacobians (set up by AssemblePA already, normally)
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, false);
    if (elem_deriv_shapes.Size() != (nnodes * space_dims * nelems)) {
        this->AssemblePA(fes);
    }
    AssembleTangentEA(nqpts,
                      nelems,
                      nnodes,
                      grad.Read(),
                      jacobian.Read(),
                      m_sim_state->GetQuadratureFunction("tangent_stiffness")->Read(),
                      ir->GetWeights().Read(),
                      elem_deriv_shapes.Read(),
                      emat.ReadWrite());
}
