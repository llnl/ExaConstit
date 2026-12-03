#pragma once

#include "mfem.hpp"

#include <cstddef>
#include <memory>

#include "periodic_bcs/mortar_assembly.hpp"
#include "periodic_bcs/mortar_pairing.hpp"
#include "periodic_bcs/periodic_box.hpp"
#include "periodic_bcs/periodic_surface.hpp"
#include "periodic_bcs/periodicity_mask.hpp"

/**
 * @file periodic_constraints.hpp
 * @brief The periodic constraint \f$C v = g\f$ as the Newton solver uses it
 *
 * ExaConstit solves for the total velocity v (total-primal convention, theory manual
 * `doc/periodic_bcs_theory.md`, §5.2). Periodicity enters as
 * - essential conditions at the pinned corners: \f$v_c = \bar L (x_c - x_0)\f$, set by the existing
 *   velocity-gradient boundary condition code on the corner true DOFs (GetCornerTrueDofs());
 * - the weak periodicity constraint \f$C v = g\f$ on the remaining boundary, with one Lagrange
 *   multiplier per row of C (§6, §13).
 *
 * The right-hand side is built from the tracked macroscopic state, never from the live boundary
 * (§3.4, (3.8)):
 * \f[
 *     g = C\,(\dot{\bar F} X), \qquad \dot{\bar F} = \bar L \bar F ,
 * \f]
 * where \f$\dot{\bar F} X\f$ is the affine field evaluated at the reference nodes. Because C never
 * couples different velocity components, \f$g_{(i,c)} = \sum_k \dot{\bar F}_{ck} G_{k,(i,c)}\f$
 * with the three fixed vectors \f$G_k = C X_k\f$ (\f$X_k\f$: the reference coordinate k put in
 * every component), computed once. \f$\bar F\f$ itself comes from the corners, which follow the
 * affine motion exactly: column k of \f$\bar F\f$ is \f$(x_{c_k} - x_{c_0}) / L_k\f$, with
 * \f$c_0\f$ the anchor corner and \f$c_k\f$ the corner one box length away along axis k (§3.1:
 * exact, not integrated in time).
 *
 * The corner columns of C are known values during a Newton iteration, so the Jacobian uses
 * \f$C_e\f$, C with those columns removed, while the residual \f$C v - g\f$ uses all columns:
 * \f$C v = C_e v + C_c v\f$, with \f$C_c\f$ the small block of corner columns (§5.3, §13.4).
 *
 * Rows: one per multiplier that exists for the current PeriodicityMask (empty rows of the assembly
 * are removed, so the multiplier block of the saddle-point system has no zero rows). A mask change
 * (SetMask()) only recombines data known since setup: the pairing and the geometric integrals of
 * every element are kept, so no quadrature or rendezvous is repeated; the rows are re-formed with
 * the new drops and the parallel matrix is rebuilt.
 *
 * Memory per rank: the surface, the geometric integrals kept from the assembly (SurfaceIntegrals)
 * and C, all proportional to this rank's share of the boundary; three multiplier-sized vectors G_k.
 * The pairing's partner copies are freed once the integrals exist. Nothing global.
 */

namespace exaconstit::periodic {

/**
 * @brief Boolean matrix that selects some columns' entries: row k has a 1 in global column
 *        first_col + selected_local[k] (collective)
 *
 * Applied to a vector of the column space it gathers the selected entries; its transpose injects
 * a vector of the selected entries back (AMGF's subspace transfer). Rows are owned by the rank
 * that selected them.
 */
std::unique_ptr<mfem::HypreParMatrix> RowSelection(MPI_Comm comm,
                                                   const mfem::Array<int>& selected_local,
                                                   HYPRE_BigInt first_col,
                                                   HYPRE_BigInt global_cols,
                                                   const HYPRE_BigInt* col_starts);

/**
 * @brief The periodic constraint C v = g of a box RVE: its matrices, corner pins, right-hand side
 *        and F_bar (see the file documentation)
 */
class PeriodicConstraints {
public:
    /**
     * @brief Build the surface, pair the mortar elements and assemble C (collective)
     *
     * @param velocity_fes The velocity space (vector H1)
     * @param ref_coords   Reference coordinates (SimulationState::GetRefCoords())
     * @param mask         Active face pairs and components
     * @param relative_tolerance Box face / edge / corner tolerance, relative to the box diagonal
     */
    PeriodicConstraints(mfem::ParFiniteElementSpace& velocity_fes,
                        const mfem::ParGridFunction& ref_coords,
                        const PeriodicityMask& mask = PeriodicityMask::Full(),
                        double relative_tolerance = 1.0e-10);

    /// Frees the setup communicator
    ~PeriodicConstraints();

    /// Change the active face pairs and components: re-assembles C (collective)
    void SetMask(const PeriodicityMask& mask);

    /**
     * @brief Velocity true DOFs fixed by the other BC tables (`[[BCs.velocity_bcs]]`, ...)
     *
     * Partial periodicity can combine with ordinary essential BCs on the faces and components that
     * are not periodic. Those DOFs are treated like a lower level of the hierarchy: they lose their
     * multiplier, and their columns are removed from the Jacobian block like the corners'.
     * Re-assembles C (collective).
     *
     * @param tdofs Local velocity true DOFs (the list ExaConstit's BC code produces)
     */
    void SetOtherEssentialTrueDofs(const mfem::Array<int>& tdofs);

    /// SetMask() and SetOtherEssentialTrueDofs() together, with one re-assembly (collective)
    void SetMaskAndOtherEssentialTrueDofs(const PeriodicityMask& mask,
                                          const mfem::Array<int>& tdofs);

    /// All essential true DOFs the mechanics operator must eliminate: the pinned corners and the
    /// other BCs' DOFs (sorted, unique). May be valid on the device only: read it on the host
    /// through HostRead().
    const mfem::Array<int>& GetEssentialTrueDofs() const {
        return m_essential_tdofs;
    }

    /// Multiplier-space true DOF of each constraint row of this rank (to carry lambda over mask
    /// changes and restarts)
    const mfem::Array<int>& GetRowTrueDofs() const {
        return m_row_tdofs;
    }

    /// The current mask
    const PeriodicityMask& GetMask() const {
        return m_mask;
    }

    /// Box geometry
    const PeriodicBox& GetBox() const {
        return *m_box;
    }

    /// Number of constraint rows (multipliers) on this rank
    int NumRows() const {
        return m_C_e->Height();
    }

    /// C with the pinned corner columns removed (zeroed): the constraint block of the Jacobian
    mfem::HypreParMatrix& GetJacobianBlock() const {
        return *m_C_e;
    }

    /// Integral of each row's multiplier, \f$\int \tilde M_i\f$ (rows of this rank)
    const mfem::Vector& GetRowIntegrals() const {
        return m_row_integrals;
    }

    /// Velocity component of each row of this rank
    const mfem::Array<int>& GetRowComponents() const {
        return m_row_component;
    }

    /**
     * @brief Global velocity true DOF of each row's own non-mortar node and component (rows of this
     *        rank)
     *
     * Each row is the multiplier of one non-mortar node in one component; this is the velocity DOF
     * at that node and component, which the condensation computes from the mortar side (theory
     * manual §14.7). These DOFs are distinct and never essential.
     */
    const mfem::Array<HYPRE_BigInt>& GetRowNonmortarTrueDofs() const {
        return m_row_nonmortar_tdofs;
    }

    /// Local velocity true DOFs pinned at the corners (essential true DOFs, §12.3). May be valid
    /// on the device only: read it on the host through HostRead().
    const mfem::Array<int>& GetCornerTrueDofs() const {
        return m_corner_tdofs;
    }

    /// \f$C v\f$ with all columns (corners included)
    void Mult(const mfem::Vector& v, mfem::Vector& Cv) const;

    /// \f$g = \sum_k \dot{\bar F}_{ck} G_k\f$ for the macroscopic rate \f$\dot{\bar F}\f$
    /// (row-major 3x3)
    void RightHandSide(const mfem::DenseMatrix& F_bar_dot, mfem::Vector& g) const;

    /**
     * @brief Exact macroscopic deformation gradient from the current corner positions (collective)
     *
     * @param current_coords Current nodal coordinates on the velocity space's nodes
     * @param F_bar          Output 3x3
     * @param anchor         If given, set to the current position of the anchor corner (the
     *                       corner at the box minimum, pinned in every tied component), size 3
     */
    void MacroscopicDeformationGradient(const mfem::ParGridFunction& current_coords,
                                        mfem::DenseMatrix& F_bar,
                                        mfem::Vector* anchor = nullptr) const;

    /**
     * @brief Rows of C applied to the reference coordinate k in every component, \f$C X_k\f$
     *
     * The row's weight times the box length along k on the rows whose jump spans axis k (the
     * face rows of face pair k and the edge rows of the edges perpendicular to it), round-off
     * (not exactly 0 on non-matching faces) on the others: the periodic diagnostics group the
     * constraint residual by axis with it, relative to the row's largest entry. Rows of this
     * rank; may be valid on the device only.
     */
    const mfem::Vector& GetCoordinateRows(int k) const {
        return m_G[static_cast<std::size_t>(k)];
    }

    /// Non-mortar elements, over all ranks, whose every node is constrained at a lower level, and
    /// that are covered by an extended neighbouring multiplier (reported at setup)
    long long NumExtendedElements() const {
        return m_num_extended_elements;
    }

    /// Such elements without a host on their rank: no multiplier tests their area (should be 0)
    long long NumElementsWithoutMultiplier() const {
        return m_num_elements_without_multiplier;
    }

    /// Order-p boundary elements, over all ranks, that are not straight-sided: the patch test is
    /// not exact on them (PeriodicSurface::GetNumNonMultilinearParents(); reported at setup)
    long long NumNonMultilinearElements() const {
        return m_surface->GetNumNonMultilinearParents();
    }

    /// Box faces meshed with both triangles and quadrilaterals at order p >= 2: the patch test is
    /// not exact on them (PeriodicSurface::GetNumMixedFaces(); reported at setup)
    int NumMixedFaces() const {
        return m_surface->GetNumMixedFaces();
    }

    /// Extra corner pins that block rigid rotations nothing else holds (0 to 3; partial masks)
    int NumRotationPins() const {
        return m_num_rotation_pins;
    }

    /// Reference coordinates of the velocity space (rigid body modes of the condensed solve)
    const mfem::ParGridFunction& GetReferenceCoordinates() const {
        return m_ref_coords;
    }

    /// Number of surface nodes on this rank (the boundary submesh's nodes)
    int NumSurfaceNodes() const {
        return m_surface->GetNumNodes();
    }

    /**
     * @brief Bytes this object holds on this rank (memory diagnostics)
     *
     * C_e, C_c, G, the row and DOF lists, the kept surface integrals and the surface's own lists:
     * all sized by the rank's boundary. Not counted: the boundary submesh, its spaces and LOR mesh
     * (MFEM objects; see PeriodicSurface::MemoryBytes()).
     */
    std::size_t MemoryBytes() const;

    /// Velocity true DOFs ordered byVDIM (the space of the reference coordinates)
    bool VelocityByVDim() const {
        return m_ref_coords.ParFESpace()->GetOrdering() == mfem::Ordering::byVDIM;
    }

private:
    /// Extra corner pins against free rigid rotations (NumRotationPins())
    int m_num_rotation_pins = 0;
    /// Assemble C for m_mask and build every derived quantity (collective)
    void Assemble();

    mfem::ParFiniteElementSpace& m_velocity_fes;
    const mfem::ParGridFunction& m_ref_coords;
    PeriodicityMask m_mask;
    /// Communicator of the setup exchanges and of the reductions of this class (a duplicate)
    MPI_Comm m_comm;
    std::unique_ptr<PeriodicBox> m_box;
    std::unique_ptr<PeriodicSurface> m_surface;
    /// Geometric integrals of the non-mortar elements, with the mortar DOFs they couple to; kept
    /// so that a mask change only recombines (no new rendezvous)
    std::unique_ptr<SurfaceIntegrals> m_integrals;
    /// Constraint rows with the corner columns removed
    std::unique_ptr<mfem::HypreParMatrix> m_C_e;
    /// The corner columns of the constraint rows (C = C_e + C_c)
    std::unique_ptr<mfem::HypreParMatrix> m_C_c;
    /// Rows of C applied to the reference coordinate k in every component, k = 0, 1, 2
    std::array<mfem::Vector, 3> m_G;
    /// \f$\int \tilde M_i\f$ of each row of this rank (GetRowIntegrals())
    mfem::Vector m_row_integrals;
    /// Velocity component of each row of this rank (GetRowComponents())
    mfem::Array<int> m_row_component;
    /// Global velocity true DOF of each row's own node and component (host only)
    mfem::Array<HYPRE_BigInt> m_row_nonmortar_tdofs;
    /// Local velocity true DOFs pinned at the corners, rotation pins included (GetCornerTrueDofs())
    mfem::Array<int> m_corner_tdofs;
    /// Velocity true DOFs of the other BC tables
    mfem::Array<int> m_other_essential_tdofs;
    /// m_corner_tdofs and m_other_essential_tdofs together
    mfem::Array<int> m_essential_tdofs;
    /// Multiplier true DOF of each constraint row
    mfem::Array<int> m_row_tdofs;
    /// Velocity L-DOFs of the four reference corners [corner][comp], -1 where not owned here,
    /// in a device-readable array for the per-step gather
    mfem::Array<int> m_reference_corner_vdof_list;
    /// Velocity L-DOFs of the anchor corner and of the corners at +L_k (index [corner][comp]); -1
    /// where the corner is not on this rank. Only the owner of the true DOF contributes.
    std::array<std::array<int, 3>, 4> m_reference_corner_vdofs;
    /// Work: the current coordinates of the four reference corners, gathered for F_bar (12 values)
    mutable mfem::Vector m_corner_values;
    /// NumExtendedElements()
    long long m_num_extended_elements = 0;
    /// NumElementsWithoutMultiplier()
    long long m_num_elements_without_multiplier = 0;
};

} // namespace exaconstit::periodic
