#include "utilities/mechanics_kernels.hpp"

#include "mfem/general/forall.hpp"

namespace exaconstit {
namespace kernel {

void ReferenceShapeGradients(const mfem::FiniteElement& el,
                             const mfem::IntegrationRule& ir,
                             double* dshape) {
    const int nnodes = el.GetDof();
    const int dim = 3;
    mfem::DenseMatrix DSh;
    for (int i = 0; i < ir.GetNPoints(); i++) {
        DSh.UseExternalData(&dshape[nnodes * dim * i], nnodes, dim);
        el.CalcDShape(ir.IntPoint(i), DSh);
    }
}

void ReorderJacobians(const int nqpts, const int nelems, const double* geom_j, double* jac) {
    const int dim = 3;
    const int DIM4 = 4;
    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};

    RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                 perm4);
    RAJA::View<double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jac, layout_jacob);

    RAJA::Layout<DIM4> layout_geom = RAJA::make_permuted_layout({{nqpts, dim, dim, nelems}}, perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> geom_j_view(geom_j,
                                                                                  layout_geom);
    // One thread per output entry, in output order, so that the writes are contiguous: entry
    // (row, col) of the Jacobian at point j_qpts of element i_elems
    mfem::forall(nelems * nqpts * dim * dim, [=] MFEM_HOST_DEVICE(int idx) {
        const int row = idx % dim;
        const int col = (idx / dim) % dim;
        const int j_qpts = (idx / (dim * dim)) % nqpts;
        const int i_elems = idx / (dim * dim * nqpts);
        J(row, col, j_qpts, i_elems) = geom_j_view(j_qpts, row, col, i_elems);
    });
}

void GradCalc(const int nqpts,
              const int nelems,
              const int global_nelems,
              const int nnodes,
              const double* jacobian_data,
              const double* loc_grad_data,
              const double* field_data,
              double* field_grad_array,
              const int* const local2global) {
    const int DIM4 = 4;
    const int DIM3 = 3;
    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};

    constexpr int dim = 3;

    // Determine the size for input data views (global data)
    const int input_nelems = local2global ? global_nelems : nelems;

    // Set up RAJA views for input data (sized for global elements)
    RAJA::Layout<DIM4> layout_jacob_input = RAJA::make_permuted_layout(
        {{dim, dim, nqpts, input_nelems}}, perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J_input(jacobian_data,
                                                                              layout_jacob_input);

    RAJA::Layout<DIM3> layout_field_input = RAJA::make_permuted_layout(
        {{nnodes, dim, input_nelems}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> field_input(
        field_data, layout_field_input);

    RAJA::Layout<DIM3> layout_loc_grad = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> loc_grad_view(
        loc_grad_data, layout_loc_grad);

    // Set up RAJA views for output data (sized for local elements)
    RAJA::Layout<DIM4> layout_grad_output = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                       perm4);
    RAJA::View<double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> field_grad_view(field_grad_array,
                                                                                layout_grad_output);

    // One thread per (element, point): the point's reference gradient sum_r u_r (x) dN_r/dxi
    // is summed in registers, mapped to physical space with J^-1 = adj(J) / det(J) and added to
    // the output once
    mfem::forall(nelems * nqpts, [=] MFEM_HOST_DEVICE(int i_point) {
        const int j_qpts = i_point % nqpts;
        const int i_local_elem = i_point / nqpts;
        // Map local element index to global element index for input data access
        const int i_global_elem = local2global ? local2global[i_local_elem] : i_local_elem;

        double adj[dim][dim];
        const double inv_det = 1.0 / Adjugate3D(&J_input(0, 0, j_qpts, i_global_elem), adj);

        // grad_ref[q][s]: derivative of field component q along reference direction s
        double grad_ref[dim][dim];
        for (int q = 0; q < dim; q++) {
            for (int s = 0; s < dim; s++) {
                double sum = 0.0;
                for (int r = 0; r < nnodes; r++) {
                    sum += field_input(r, q, i_global_elem) * loc_grad_view(r, s, j_qpts);
                }
                grad_ref[q][s] = sum;
            }
        }
        for (int t = 0; t < dim; t++) {
            for (int q = 0; q < dim; q++) {
                double sum = 0.0;
                for (int s = 0; s < dim; s++) {
                    sum += grad_ref[q][s] * adj[s][t];
                }
                field_grad_view(q, t, j_qpts, i_local_elem) += sum * inv_det;
            }
        }
    });
} // end GradCalc

void ElementAveragedShapeGradients(const int nqpts,
                                   const int nelems,
                                   const int nnodes,
                                   const double* jacobian_data,
                                   const double* loc_grad_data,
                                   const double* weights,
                                   double* bbar_data,
                                   const int* const local2global) {
    const std::ptrdiff_t jac_elem_stride = 9 * static_cast<std::ptrdiff_t>(nqpts);
    const int dshape_qpt_stride = 3 * nnodes;
    const int bbar_elem_stride = 3 * nnodes;
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_local) {
        // Input arrays are indexed by the global element, output by the local one.
        const int i_input = local2global ? local2global[i_local] : i_local;
        const double* jac_elem = jacobian_data + i_input * jac_elem_stride;
        double* bbar = bbar_data + static_cast<std::ptrdiff_t>(i_local) * bbar_elem_stride;
        for (int i = 0; i < bbar_elem_stride; ++i) {
            bbar[i] = 0.0;
        }
        double volume = 0.0;
        for (int q = 0; q < nqpts; ++q) {
            BBarAccumulateQpt(nnodes,
                              jac_elem + 9 * q,
                              loc_grad_data + q * dshape_qpt_stride,
                              weights[q],
                              bbar,
                              volume);
        }
        BBarFinalize(nnodes, volume, bbar);
    });
}

void ApplyBBarVelocityGradient(const int nqpts,
                               const int nelems,
                               const int nnodes,
                               const double* bbar_data,
                               const double* vel_data,
                               double* vel_grad_data,
                               const int* const local2global) {
    const int elem_stride = 3 * nnodes;
    const std::ptrdiff_t vgrad_elem_stride = 9 * static_cast<std::ptrdiff_t>(nqpts);
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_local) {
        const int i_input = local2global ? local2global[i_local] : i_local;
        // tr_bar is element-constant: computed once, applied at every point.
        const double tr_bar = BBarTrace(
            nnodes,
            bbar_data + static_cast<std::ptrdiff_t>(i_local) * elem_stride,
            vel_data + static_cast<std::ptrdiff_t>(i_input) * elem_stride);
        double* vgrad_elem = vel_grad_data + i_local * vgrad_elem_stride;
        for (int q = 0; q < nqpts; ++q) {
            BBarCorrectVelocityGradient(tr_bar, vgrad_elem + 9 * q);
        }
    });
}
} // end namespace kernel
} // end namespace exaconstit