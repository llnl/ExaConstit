/**
 * @file mechanics_integrators.cpp
 * @brief ExaNLFIntegrator and ICExaNLFIntegrator: the element-by-element assembly of the
 * residual vector and the tangent stiffness matrix, and the geometry setup of the PA and EA
 * kernels
 *
 * @details The element-by-element routines (AssembleElementVector, AssembleElementGrad) are
 * MFEM's LEGACY assembly path. FULL assembly builds its matrix from the EA kernels
 * (mechanics_integrators_ea.cpp) instead; these routines remain the reference that
 * test_integrators checks the PA and EA kernels against.
 */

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

const mfem::IntegrationRule& ExaNLFIntegrator::SetupGeometry(const mfem::FiniteElementSpace& fes,
                                                             bool update_jacobians) {
    mfem::Mesh* mesh = fes.GetMesh();
    const mfem::FiniteElement& el = *fes.GetTypicalFE();
    m_typical_fe = &el;
    space_dims = el.GetDim();
    const mfem::IntegrationRule* ir = &(
        mfem::IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 1));

    nqpts = ir->GetNPoints();
    nnodes = el.GetDof();
    nelems = fes.GetNE();
    m_ndofs = fes.GetNDofs();
    m_by_vdim = (fes.GetOrdering() == mfem::Ordering::byVDIM);

    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;

    // The reference derivatives do not change, so they are computed once
    if (grad.Size() != (nqpts * dim * nnodes)) {
        grad.SetSize(nqpts * dim * nnodes, mfem::Device::GetMemoryType());
        exaconstit::kernel::ReferenceShapeGradients(el, *ir, grad.HostWrite());
        grad.UseDevice(true);
    }

    const bool resized = (jacobian.Size() != (dim * dim * nqpts * nelems));
    if (resized) {
        jacobian.SetSize(dim * dim * nqpts * nelems, mfem::Device::GetMemoryType());
        jacobian.UseDevice(true);
    }
    if (update_jacobians || resized) {
        const mfem::GeometricFactors* geom = mesh->GetGeometricFactors(
            *ir, mfem::GeometricFactors::JACOBIANS);
        exaconstit::kernel::ReorderJacobians(nqpts, nelems, geom->J.Read(), jacobian.Write());
    }
    return *ir;
}

// Outside of the UMAT function calls this should be the function called
// to assemble our residual vectors.
void ExaNLFIntegrator::AssembleElementVector(const mfem::FiniteElement& el,
                                             mfem::ElementTransformation& Ttr,
                                             const mfem::Vector& elfun,
                                             mfem::Vector& elvect) {
    CALI_CXX_MARK_SCOPE("enlfi_assembleElemVec");
    int dof = el.GetDof(), dim = el.GetDim();

    mfem::DenseMatrix DSh, DS;
    mfem::DenseMatrix Jpt;
    mfem::DenseMatrix PMatI, PMatO;
    // This is our stress tensor
    mfem::DenseMatrix P(3);

    DSh.SetSize(dof, dim);
    DS.SetSize(dof, dim);
    Jpt.SetSize(dim);

    // PMatI would be our velocity in this case
    PMatI.UseExternalData(elfun.GetData(), dof, dim);
    elvect.SetSize(dof * dim);

    // PMatO would be our residual vector
    elvect = 0.0;
    PMatO.UseExternalData(elvect.HostReadWrite(), dof, dim);

    const mfem::IntegrationRule* ir = IntRule;
    if (!ir) {
        ir = &(mfem::IntRules.Get(el.GetGeomType(),
                                  2 * el.GetOrder() + 1)); // must match quadrature space
    }

    for (int i = 0; i < ir->GetNPoints(); i++) {
        const mfem::IntegrationPoint& ip = ir->IntPoint(i);
        Ttr.SetIntPoint(&ip);

        // compute Jacobian of the transformation
        Jpt = Ttr.InverseJacobian(); // Jrt = dxi / dX

        el.CalcDShape(ip, DSh);
        Mult(DSh, Jpt, DS); // dN_a(xi) / dX = dN_a(xi)/dxi * dxi/dX

        double stress[6];
        GetQFData(
            Ttr.ElementNo, i, stress, m_sim_state->GetQuadratureFunction("cauchy_stress_end"));
        // Could probably later have this only set once...
        // Would reduce the number mallocs that we're doing and
        // should potentially provide a small speed boost.
        /**
         * @brief Map Voigt notation stress components to full 3x3 symmetric stress tensor.
         *
         * Converts stress data from Voigt notation [σ_xx, σ_yy, σ_zz, σ_xy, σ_xz, σ_yz]
         * to full symmetric 3x3 stress tensor for use in matrix operations.
         * The symmetry is enforced by setting P(i,j) = P(j,i) for off-diagonal terms.
         */
        P(0, 0) = stress[0];
        P(1, 1) = stress[1];
        P(2, 2) = stress[2];
        P(1, 2) = stress[3];
        P(0, 2) = stress[4];
        P(0, 1) = stress[5];

        P(2, 1) = P(1, 2);
        P(2, 0) = P(0, 2);
        P(1, 0) = P(0, 1);

        DS *= (Ttr.Weight() * ip.weight);
        AddMult(DS, P, PMatO);
    }

    return;
}

void ExaNLFIntegrator::AssembleElementGrad(const mfem::FiniteElement& el,
                                           mfem::ElementTransformation& Ttr,
                                           const mfem::Vector& /*elfun*/,
                                           mfem::DenseMatrix& elmat) {
    CALI_CXX_MARK_SCOPE("enlfi_assembleElemGrad");
    int dof = el.GetDof(), dim = el.GetDim();

    mfem::DenseMatrix DSh, DS, Jrt;

    // Now time to start assembling stuff
    mfem::DenseMatrix grad_trans, temp;
    mfem::DenseMatrix tan_stiff;

    constexpr int ngrad_dim2 = 36;
    double matGrad[ngrad_dim2];

    // temp1 is now going to become the transpose Bmatrix as seen in
    // [B^t][tan_stiff][B]
    grad_trans.SetSize(dof * dim, 6);
    // We need a temp matrix to store our first matrix results as seen in here
    temp.SetSize(6, dof * dim);

    tan_stiff.UseExternalData(&matGrad[0], 6, 6);

    DSh.SetSize(dof, dim);
    DS.SetSize(dof, dim);
    Jrt.SetSize(dim);
    elmat.SetSize(dof * dim);

    const mfem::IntegrationRule* ir = IntRule;
    if (!ir) {
        ir = &(mfem::IntRules.Get(el.GetGeomType(),
                                  2 * el.GetOrder() + 1)); // <--- must match quadrature space
    }

    elmat = 0.0;

    for (int i = 0; i < ir->GetNPoints(); i++) {
        const mfem::IntegrationPoint& ip = ir->IntPoint(i);
        Ttr.SetIntPoint(&ip);
        CalcInverse(Ttr.Jacobian(), Jrt);

        el.CalcDShape(ip, DSh);
        Mult(DSh, Jrt, DS);

        GetQFData(
            Ttr.ElementNo, i, matGrad, m_sim_state->GetQuadratureFunction("tangent_stiffness"));
        // temp1 is B^t
        GenerateGradMatrix(DS, grad_trans);
        // We multiple our quadrature wts here to our tan_stiff matrix
        tan_stiff *= ip.weight * Ttr.Weight();
        // We use kgeom as a temporary matrix
        // kgeom = [Cstiff][B]
        MultABt(tan_stiff, grad_trans, temp);
        // We now add our [B^t][kgeom] product to our tangent stiffness matrix that
        // we want to output to our material tangent stiffness matrix
        AddMult(grad_trans, temp, elmat);
    }

    return;
}

// Outside of the UMAT function calls this should be the function called
// to assemble our residual vectors.
void ICExaNLFIntegrator::AssembleElementVector(const mfem::FiniteElement& el,
                                               mfem::ElementTransformation& Ttr,
                                               const mfem::Vector& elfun,
                                               mfem::Vector& elvect) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleElemVec");
    int dof = el.GetDof(), dim = el.GetDim();

    mfem::DenseMatrix DSh, DS, elem_deriv_shapes_loc;
    mfem::DenseMatrix Jpt;
    mfem::DenseMatrix PMatI, PMatO;
    // This is our stress tensor
    mfem::DenseMatrix P;
    mfem::DenseMatrix grad_trans;
    // temp1 is now going to become the transpose Bmatrix as seen in
    // [B^t][tan_stiff][B]
    grad_trans.SetSize(dof * dim, 6);

    DSh.SetSize(dof, dim);
    DS.SetSize(dof, dim);
    elem_deriv_shapes_loc.SetSize(dof, dim);
    elem_deriv_shapes_loc = 0.0;
    Jpt.SetSize(dim);

    // PMatI would be our velocity in this case
    PMatI.UseExternalData(elfun.GetData(), dof, dim);
    elvect.SetSize(dof * dim);

    // PMatO would be our residual vector
    elvect = 0.0;
    PMatO.UseExternalData(elvect.HostReadWrite(), dof * dim, 1);

    const mfem::IntegrationRule* ir = IntRule;
    if (!ir) {
        ir = &(mfem::IntRules.Get(el.GetGeomType(),
                                  2 * el.GetOrder() + 1)); // must match quadrature space
    }

    const mfem::IntegrationRule* irc = &(
        mfem::IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 1));
    double eVol = 0.0;
    /**
     * @brief Compute element-averaged shape function derivatives for B-bar method.
     *
     * This loop integrates shape function derivatives over the entire element volume
     * to compute volume-averaged quantities needed for the B-bar method. The averaged
     * derivatives prevent volumetric locking in incompressible material problems.
     *
     * Process:
     * 1. Integrate ∂N/∂x derivatives weighted by Jacobian and quadrature weights
     * 2. Accumulate total element volume (eVol)
     * 3. Normalize by total volume to obtain element averages
     */
    for (int i = 0; i < irc->GetNPoints(); i++) {
        const mfem::IntegrationPoint& ip = irc->IntPoint(i);
        Ttr.SetIntPoint(&ip);

        // Shared B-bar implementation (utilities/mechanics_kernels.hpp): the same element
        // averages the PA/EA setup and the material models use.
        el.CalcDShape(ip, DSh);
        exaconstit::kernel::BBarAccumulateQpt(dof,
                                              Ttr.Jacobian().GetData(),
                                              DSh.GetData(),
                                              ip.weight,
                                              elem_deriv_shapes_loc.GetData(),
                                              eVol);
    }

    exaconstit::kernel::BBarFinalize(dof, eVol, elem_deriv_shapes_loc.GetData());

    double stress[6];

    P.UseExternalData(&stress[0], 6, 1);

    for (int i = 0; i < ir->GetNPoints(); i++) {
        const mfem::IntegrationPoint& ip = ir->IntPoint(i);
        Ttr.SetIntPoint(&ip);

        // compute Jacobian of the transformation
        Jpt = Ttr.InverseJacobian(); // Jrt = dxi / dX

        el.CalcDShape(ip, DSh);
        Mult(DSh, Jpt, DS); // dN_a(xi) / dX = dN_a(xi)/dxi * dxi/dX

        GetQFData(
            Ttr.ElementNo, i, stress, m_sim_state->GetQuadratureFunction("cauchy_stress_end"));
        GenerateGradBarMatrix(DS, elem_deriv_shapes_loc, grad_trans);

        grad_trans *= (ip.weight * Ttr.Weight());
        AddMult(grad_trans, P, PMatO);
    }

    return;
}

void ICExaNLFIntegrator::AssembleElementGrad(const mfem::FiniteElement& el,
                                             mfem::ElementTransformation& Ttr,
                                             const mfem::Vector& /*elfun*/,
                                             mfem::DenseMatrix& elmat) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleElemGrad");
    int dof = el.GetDof(), dim = el.GetDim();

    mfem::DenseMatrix DSh, DS, elem_deriv_shapes_loc, Jrt;

    // Now time to start assembling stuff
    mfem::DenseMatrix grad_trans, temp;
    mfem::DenseMatrix tan_stiff;

    constexpr int ngrad_dim2 = 36;
    double matGrad[ngrad_dim2];

    // temp1 is now going to become the transpose Bmatrix as seen in
    // [B^t][tan_stiff][B]
    grad_trans.SetSize(dof * dim, 6);
    // We need a temp matrix to store our first matrix results as seen in here
    temp.SetSize(6, dof * dim);

    tan_stiff.UseExternalData(&matGrad[0], 6, 6);

    DSh.SetSize(dof, dim);
    DS.SetSize(dof, dim);
    elem_deriv_shapes_loc.SetSize(dof, dim);
    elem_deriv_shapes_loc = 0.0;
    Jrt.SetSize(dim);
    elmat.SetSize(dof * dim);

    const mfem::IntegrationRule* ir = IntRule;
    if (!ir) {
        ir = &(mfem::IntRules.Get(el.GetGeomType(),
                                  2 * el.GetOrder() + 1)); // <--- must match quadrature space
    }

    elmat = 0.0;

    const mfem::IntegrationRule* irc = &(
        mfem::IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 1));
    double eVol = 0.0;

    for (int i = 0; i < irc->GetNPoints(); i++) {
        const mfem::IntegrationPoint& ip = irc->IntPoint(i);
        Ttr.SetIntPoint(&ip);

        // Shared B-bar implementation (utilities/mechanics_kernels.hpp): the same element
        // averages the PA/EA setup and the material models use.
        el.CalcDShape(ip, DSh);
        exaconstit::kernel::BBarAccumulateQpt(dof,
                                              Ttr.Jacobian().GetData(),
                                              DSh.GetData(),
                                              ip.weight,
                                              elem_deriv_shapes_loc.GetData(),
                                              eVol);
    }

    exaconstit::kernel::BBarFinalize(dof, eVol, elem_deriv_shapes_loc.GetData());

    for (int i = 0; i < ir->GetNPoints(); i++) {
        const mfem::IntegrationPoint& ip = ir->IntPoint(i);
        Ttr.SetIntPoint(&ip);
        CalcInverse(Ttr.Jacobian(), Jrt);

        el.CalcDShape(ip, DSh);
        Mult(DSh, Jrt, DS);

        GetQFData(
            Ttr.ElementNo, i, matGrad, m_sim_state->GetQuadratureFunction("tangent_stiffness"));
        // temp1 is B^t
        GenerateGradBarMatrix(DS, elem_deriv_shapes_loc, grad_trans);
        // We multiple our quadrature wts here to our tan_stiff matrix
        tan_stiff *= ip.weight * Ttr.Weight();
        // We use kgeom as a temporary matrix
        // kgeom = [Cstiff][B]
        MultABt(tan_stiff, grad_trans, temp);
        // We now add our [B^t][kgeom] product to our tangent stiffness matrix that
        // we want to output to our material tangent stiffness matrix
        AddMult(grad_trans, temp, elmat);
    }

    return;
}
