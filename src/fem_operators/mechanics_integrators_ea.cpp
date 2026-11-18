// ExaNLFIntegrator and ICExaNLFIntegrator: element assembly (EA) of the tangent stiffness.

#include "fem_operators/mechanics_integrators.hpp"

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
void ExaNLFIntegrator::AssembleEA(const mfem::FiniteElementSpace& fes, mfem::Vector& emat) {
    CALI_CXX_MARK_SCOPE("enlfi_assembleEA");
    mfem::Mesh* mesh = fes.GetMesh();
    const mfem::FiniteElement& el = *fes.GetTypicalFE();
    space_dims = el.GetDim();
    const mfem::IntegrationRule* ir = &(
        mfem::IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 1));

    nqpts = ir->GetNPoints();
    nnodes = el.GetDof();
    nelems = fes.GetNE();
    auto W = ir->GetWeights().Read();

    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;

    if (grad.Size() != (nqpts * dim * nnodes)) {
        grad.SetSize(nqpts * dim * nnodes, mfem::Device::GetMemoryType());
        {
            mfem::DenseMatrix DSh;
            const int offset = nnodes * dim;
            double* qpts_dshape_data = grad.HostReadWrite();
            for (int i = 0; i < nqpts; i++) {
                const mfem::IntegrationPoint& ip = ir->IntPoint(i);
                DSh.UseExternalData(&qpts_dshape_data[offset * i], nnodes, dim);
                el.CalcDShape(ip, DSh);
            }
        }
        grad.UseDevice(true);
    }

    // geom->J really isn't going to work for us as of right now. We could just reorder it
    // to the version that we want it to be in instead...
    if (jacobian.Size() != (dim * dim * nqpts * nelems)) {
        jacobian.SetSize(dim * dim * nqpts * nelems, mfem::Device::GetMemoryType());
        jacobian.UseDevice(true);

        geom = mesh->GetGeometricFactors(*ir, mfem::GeometricFactors::JACOBIANS);

        const int DIM4 = 4;
        std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};

        RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                     perm4);
        RAJA::View<double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jacobian.ReadWrite(),
                                                                      layout_jacob);

        RAJA::Layout<DIM4> layout_geom = RAJA::make_permuted_layout({{nqpts, dim, dim, nelems}},
                                                                    perm4);
        RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> geom_j_view(
            geom->J.Read(), layout_geom);
        const int nqpts_ = nqpts;
        const int dim_ = dim;
        mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i) {
            for (int j = 0; j < nqpts_; j++) {
                for (int k = 0; k < dim_; k++) {
                    for (int l = 0; l < dim_; l++) {
                        J(l, k, j, i) = geom_j_view(j, l, k, i);
                    }
                }
            }
        });
    }

    const int DIM2 = 2;
    const int DIM3 = 3;
    const int DIM4 = 4;

    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM2> perm2{{1, 0}};

    // bunch of helper RAJA views to make dealing with data easier down below in our kernel.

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

    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;
    // This loop we'll want to parallelize the rest are all serial for now.
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        double adj[dim_ * dim_];
        double c_detJ;
        // So, we're going to say this view is constant however we're going to mutate the values
        // only in that one scoped section for the quadrature points.
        RAJA::View<const double, RAJA::Layout<DIM2, RAJA::Index_type, 0>> A(&adj[0], layout_adj);
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            // If we scope this then we only need to carry half the number of variables around
            // with us for the adjugate term.
            {
                const double J11 = J(0, 0, j_qpts, i_elems); // 0,0
                const double J21 = J(1, 0, j_qpts, i_elems); // 1,0
                const double J31 = J(2, 0, j_qpts, i_elems); // 2,0
                const double J12 = J(0, 1, j_qpts, i_elems); // 0,1
                const double J22 = J(1, 1, j_qpts, i_elems); // 1,1
                const double J32 = J(2, 1, j_qpts, i_elems); // 2,1
                const double J13 = J(0, 2, j_qpts, i_elems); // 0,2
                const double J23 = J(1, 2, j_qpts, i_elems); // 1,2
                const double J33 = J(2, 2, j_qpts, i_elems); // 2,2
                const double detJ = J11 * (J22 * J33 - J32 * J23) -
                                    /* */ J21 * (J12 * J33 - J32 * J13) +
                                    /* */ J31 * (J12 * J23 - J22 * J13);
                c_detJ = 1.0 / detJ * W[j_qpts];
                // adj(J)
                adj[0] = (J22 * J33) - (J23 * J32); // 0,0
                adj[1] = (J32 * J13) - (J12 * J33); // 0,1
                adj[2] = (J12 * J23) - (J22 * J13); // 0,2
                adj[3] = (J31 * J23) - (J21 * J33); // 1,0
                adj[4] = (J11 * J33) - (J13 * J31); // 1,1
                adj[5] = (J21 * J13) - (J11 * J23); // 1,2
                adj[6] = (J21 * J32) - (J31 * J22); // 2,0
                adj[7] = (J31 * J12) - (J11 * J32); // 2,1
                adj[8] = (J11 * J22) - (J12 * J21); // 2,2
            }
            for (int knds = 0; knds < nnodes_; knds++) {
                const double bx = Gt(knds, 0, j_qpts) * A(0, 0) + Gt(knds, 1, j_qpts) * A(0, 1) +
                                  Gt(knds, 2, j_qpts) * A(0, 2);

                const double by = Gt(knds, 0, j_qpts) * A(1, 0) + Gt(knds, 1, j_qpts) * A(1, 1) +
                                  Gt(knds, 2, j_qpts) * A(1, 2);

                const double bz = Gt(knds, 0, j_qpts) * A(2, 0) + Gt(knds, 1, j_qpts) * A(2, 1) +
                                  Gt(knds, 2, j_qpts) * A(2, 2);

                const double k11x = c_detJ *
                                    (bx * K(0, 0, j_qpts, i_elems) + by * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 4, j_qpts, i_elems));
                const double k11y = c_detJ *
                                    (bx * K(5, 0, j_qpts, i_elems) + by * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 4, j_qpts, i_elems));
                const double k11z = c_detJ *
                                    (bx * K(4, 0, j_qpts, i_elems) + by * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 4, j_qpts, i_elems));

                const double k12x = c_detJ *
                                    (bx * K(0, 5, j_qpts, i_elems) + by * K(0, 1, j_qpts, i_elems) +
                                     bz * K(0, 3, j_qpts, i_elems));
                const double k12y = c_detJ *
                                    (bx * K(5, 5, j_qpts, i_elems) + by * K(5, 1, j_qpts, i_elems) +
                                     bz * K(5, 3, j_qpts, i_elems));
                const double k12z = c_detJ *
                                    (bx * K(4, 5, j_qpts, i_elems) + by * K(4, 1, j_qpts, i_elems) +
                                     bz * K(4, 3, j_qpts, i_elems));

                const double k13x = c_detJ *
                                    (bx * K(0, 4, j_qpts, i_elems) + by * K(0, 3, j_qpts, i_elems) +
                                     bz * K(0, 2, j_qpts, i_elems));
                const double k13y = c_detJ *
                                    (bx * K(5, 4, j_qpts, i_elems) + by * K(5, 3, j_qpts, i_elems) +
                                     bz * K(5, 2, j_qpts, i_elems));
                const double k13z = c_detJ *
                                    (bx * K(4, 4, j_qpts, i_elems) + by * K(4, 3, j_qpts, i_elems) +
                                     bz * K(4, 2, j_qpts, i_elems));

                const double k21x = c_detJ *
                                    (bx * K(5, 0, j_qpts, i_elems) + by * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 4, j_qpts, i_elems));
                const double k21y = c_detJ *
                                    (bx * K(1, 0, j_qpts, i_elems) + by * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 4, j_qpts, i_elems));
                const double k21z = c_detJ *
                                    (bx * K(3, 0, j_qpts, i_elems) + by * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 4, j_qpts, i_elems));

                const double k22x = c_detJ *
                                    (bx * K(5, 5, j_qpts, i_elems) + by * K(5, 1, j_qpts, i_elems) +
                                     bz * K(5, 3, j_qpts, i_elems));
                const double k22y = c_detJ *
                                    (bx * K(1, 5, j_qpts, i_elems) + by * K(1, 1, j_qpts, i_elems) +
                                     bz * K(1, 3, j_qpts, i_elems));
                const double k22z = c_detJ *
                                    (bx * K(3, 5, j_qpts, i_elems) + by * K(3, 1, j_qpts, i_elems) +
                                     bz * K(3, 3, j_qpts, i_elems));

                const double k23x = c_detJ *
                                    (bx * K(5, 4, j_qpts, i_elems) + by * K(5, 3, j_qpts, i_elems) +
                                     bz * K(5, 2, j_qpts, i_elems));
                const double k23y = c_detJ *
                                    (bx * K(1, 4, j_qpts, i_elems) + by * K(1, 3, j_qpts, i_elems) +
                                     bz * K(1, 2, j_qpts, i_elems));
                const double k23z = c_detJ *
                                    (bx * K(3, 4, j_qpts, i_elems) + by * K(3, 3, j_qpts, i_elems) +
                                     bz * K(3, 2, j_qpts, i_elems));

                const double k31x = c_detJ *
                                    (bx * K(4, 0, j_qpts, i_elems) + by * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 4, j_qpts, i_elems));
                const double k31y = c_detJ *
                                    (bx * K(3, 0, j_qpts, i_elems) + by * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 4, j_qpts, i_elems));
                const double k31z = c_detJ *
                                    (bx * K(2, 0, j_qpts, i_elems) + by * K(2, 5, j_qpts, i_elems) +
                                     bz * K(2, 4, j_qpts, i_elems));

                const double k32x = c_detJ *
                                    (bx * K(4, 5, j_qpts, i_elems) + by * K(4, 1, j_qpts, i_elems) +
                                     bz * K(4, 3, j_qpts, i_elems));
                const double k32y = c_detJ *
                                    (bx * K(3, 5, j_qpts, i_elems) + by * K(3, 1, j_qpts, i_elems) +
                                     bz * K(3, 3, j_qpts, i_elems));
                const double k32z = c_detJ *
                                    (bx * K(2, 5, j_qpts, i_elems) + by * K(2, 1, j_qpts, i_elems) +
                                     bz * K(2, 3, j_qpts, i_elems));

                const double k33x = c_detJ *
                                    (bx * K(4, 4, j_qpts, i_elems) + by * K(4, 3, j_qpts, i_elems) +
                                     bz * K(4, 2, j_qpts, i_elems));
                const double k33y = c_detJ *
                                    (bx * K(3, 4, j_qpts, i_elems) + by * K(3, 3, j_qpts, i_elems) +
                                     bz * K(3, 2, j_qpts, i_elems));
                const double k33z = c_detJ *
                                    (bx * K(2, 4, j_qpts, i_elems) + by * K(2, 3, j_qpts, i_elems) +
                                     bz * K(2, 2, j_qpts, i_elems));

                for (int lnds = 0; lnds < nnodes_; lnds++) {
                    const double gx = Gt(lnds, 0, j_qpts) * A(0, 0) +
                                      Gt(lnds, 1, j_qpts) * A(0, 1) + Gt(lnds, 2, j_qpts) * A(0, 2);

                    const double gy = Gt(lnds, 0, j_qpts) * A(1, 0) +
                                      Gt(lnds, 1, j_qpts) * A(1, 1) + Gt(lnds, 2, j_qpts) * A(1, 2);

                    const double gz = Gt(lnds, 0, j_qpts) * A(2, 0) +
                                      Gt(lnds, 1, j_qpts) * A(2, 1) + Gt(lnds, 2, j_qpts) * A(2, 2);

                    E(lnds, knds, i_elems) += gx * k11x + gy * k11y + gz * k11z;
                    E(lnds, knds + nnodes_, i_elems) += gx * k12x + gy * k12y + gz * k12z;
                    E(lnds, knds + 2 * nnodes_, i_elems) += gx * k13x + gy * k13y + gz * k13z;

                    E(lnds + nnodes_, knds, i_elems) += gx * k21x + gy * k21y + gz * k21z;
                    E(lnds + nnodes_, knds + nnodes_, i_elems) += gx * k22x + gy * k22y + gz * k22z;
                    E(lnds + nnodes_, knds + 2 * nnodes_, i_elems) += gx * k23x + gy * k23y +
                                                                      gz * k23z;

                    E(lnds + 2 * nnodes_, knds, i_elems) += gx * k31x + gy * k31y + gz * k31z;
                    E(lnds + 2 * nnodes_, knds + nnodes_, i_elems) += gx * k32x + gy * k32y +
                                                                      gz * k32z;
                    E(lnds + 2 * nnodes_, knds + 2 * nnodes_, i_elems) += gx * k33x + gy * k33y +
                                                                          gz * k33z;
                }
            }
        }
    });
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
    const mfem::FiniteElement& el = *fes.GetTypicalFE();
    space_dims = el.GetDim();
    const mfem::IntegrationRule* ir = &(
        mfem::IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 1));

    nqpts = ir->GetNPoints();
    nnodes = el.GetDof();
    nelems = fes.GetNE();
    auto W = ir->GetWeights().Read();

    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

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
            // If we scope this then we only need to carry half the number of variables around
            // with us for the adjugate term.
            {
                const double J11 = J(0, 0, j_qpts, i_elems); // 0,0
                const double J21 = J(1, 0, j_qpts, i_elems); // 1,0
                const double J31 = J(2, 0, j_qpts, i_elems); // 2,0
                const double J12 = J(0, 1, j_qpts, i_elems); // 0,1
                const double J22 = J(1, 1, j_qpts, i_elems); // 1,1
                const double J32 = J(2, 1, j_qpts, i_elems); // 2,1
                const double J13 = J(0, 2, j_qpts, i_elems); // 0,2
                const double J23 = J(1, 2, j_qpts, i_elems); // 1,2
                const double J33 = J(2, 2, j_qpts, i_elems); // 2,2
                const double detJ = J11 * (J22 * J33 - J32 * J23) -
                                    /* */ J21 * (J12 * J33 - J32 * J13) +
                                    /* */ J31 * (J12 * J23 - J22 * J13);
                idetJ = 1.0 / detJ;
                c_detJ = detJ * W[j_qpts];
                // adj(J)
                adj[0] = (J22 * J33) - (J23 * J32); // 0,0
                adj[1] = (J32 * J13) - (J12 * J33); // 0,1
                adj[2] = (J12 * J23) - (J22 * J13); // 0,2
                adj[3] = (J31 * J23) - (J21 * J33); // 1,0
                adj[4] = (J11 * J33) - (J13 * J31); // 1,1
                adj[5] = (J21 * J13) - (J11 * J23); // 1,2
                adj[6] = (J21 * J32) - (J31 * J22); // 2,0
                adj[7] = (J31 * J12) - (J11 * J32); // 2,1
                adj[8] = (J11 * J22) - (J12 * J21); // 2,2
            }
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
