#include "periodic_bcs/periodic_constraints.hpp"

#include "utilities/mechanics_log.hpp"

#include <algorithm>

#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/mortar_assembly.hpp"

namespace exaconstit::periodic {

namespace {
/// Constraint entries below this fraction of their row's largest entry are round-off (dropped)
constexpr double ROUND_OFF_TOLERANCE = 1.0e-12;
} // namespace

std::unique_ptr<mfem::HypreParMatrix> RowSelection(MPI_Comm comm,
                                                   const mfem::Array<int>& selected_local,
                                                   HYPRE_BigInt first_col,
                                                   HYPRE_BigInt global_cols,
                                                   const HYPRE_BigInt* col_starts) {
    const HYPRE_BigInt num_local = selected_local.Size();
    HYPRE_BigInt end = 0, global_rows = 0;
    MPI_Scan(&num_local, &end, 1, HYPRE_MPI_BIG_INT, MPI_SUM, comm);
    MPI_Allreduce(&num_local, &global_rows, 1, HYPRE_MPI_BIG_INT, MPI_SUM, comm);
    HYPRE_BigInt row_starts[2] = {end - num_local, end};
    mfem::Array<int> I(static_cast<int>(num_local) + 1);
    mfem::Array<HYPRE_BigInt> J(static_cast<int>(num_local));
    mfem::Vector data(static_cast<int>(num_local));
    for (int k = 0; k < num_local; k++) {
        I[k] = k;
        J[k] = first_col + selected_local[k];
        data(k) = 1.0;
    }
    I[static_cast<int>(num_local)] = static_cast<int>(num_local);
    return std::make_unique<mfem::HypreParMatrix>(comm,
                                                  static_cast<int>(num_local),
                                                  global_rows,
                                                  global_cols,
                                                  I.GetData(),
                                                  J.GetData(),
                                                  data.HostRead(),
                                                  row_starts,
                                                  col_starts);
}

PeriodicConstraints::PeriodicConstraints(mfem::ParFiniteElementSpace& velocity_fes,
                                         const mfem::ParGridFunction& ref_coords,
                                         const PeriodicityMask& mask,
                                         double relative_tolerance)
    : m_velocity_fes(velocity_fes), m_ref_coords(ref_coords), m_mask(mask) {
    CALI_CXX_MARK_SCOPE("periodic_constraints_setup");
    MPI_Comm_dup(velocity_fes.GetComm(), &m_comm);
    m_box = std::make_unique<PeriodicBox>(ref_coords, relative_tolerance);
    m_surface = std::make_unique<PeriodicSurface>(*m_box, velocity_fes, ref_coords);
    // The pairing is needed only to integrate: the integrals hold the mortar DOFs they couple to
    const MortarPairing pairing = PairMortarElements(*m_box, *m_surface, m_comm);
    m_integrals = std::make_unique<SurfaceIntegrals>(IntegrateSurface(*m_surface, pairing));
    Assemble();
}

PeriodicConstraints::~PeriodicConstraints() {
    MPI_Comm_free(&m_comm);
}

void PeriodicConstraints::SetMask(const PeriodicityMask& mask) {
    m_mask = mask;
    Assemble();
}

void PeriodicConstraints::SetOtherEssentialTrueDofs(const mfem::Array<int>& tdofs) {
    m_other_essential_tdofs = tdofs;
    Assemble();
}

void PeriodicConstraints::SetMaskAndOtherEssentialTrueDofs(const PeriodicityMask& mask,
                                                           const mfem::Array<int>& tdofs) {
    m_mask = mask;
    m_other_essential_tdofs = tdofs;
    Assemble();
}

void PeriodicConstraints::Assemble() {
    CALI_CXX_MARK_SCOPE("periodic_constraints_assemble");
    // Surface nodes fixed by the other BC tables: their true-DOF marker, prolongated to this rank's
    // L-DOFs (so shared nodes are flagged on every rank that holds them)
    std::vector<std::array<bool, 3>> constrained_elsewhere;
    // Collective decision: every rank must take the same branch (the prolongation communicates)
    int any_other = m_other_essential_tdofs.Size() > 0;
    MPI_Allreduce(MPI_IN_PLACE, &any_other, 1, MPI_INT, MPI_MAX, m_comm);
    if (any_other) {
        mfem::Vector marker_t(m_velocity_fes.GetTrueVSize()), marker_l(m_velocity_fes.GetVSize());
        marker_t = 0.0;
        for (int t : m_other_essential_tdofs) {
            marker_t(t) = 1.0;
        }
        m_velocity_fes.GetProlongationMatrix()->Mult(marker_t, marker_l);
        marker_l.HostRead();
        constrained_elsewhere.resize(m_surface->GetNumNodes());
        for (int node = 0; node < m_surface->GetNumNodes(); node++) {
            for (int c = 0; c < 3; c++) {
                constrained_elsewhere[node][c] = marker_l(m_surface->GetVelocityVDof(node, c)) >
                                                 0.5;
            }
        }
    }
    AssembledConstraints ac = AssembleMortarConstraints(
        *m_surface, *m_integrals, m_velocity_fes, m_mask, constrained_elsewhere);
    mfem::ParFiniteElementSpace& mfes = m_surface->GetMultiplierSpace();

    // Keep the non-empty rows. Velocity component of each multiplier true DOF from the L-DOF maps.
    // Also the velocity true DOF at the same node and component (the row's non-mortar DOF, §14.7).
    mfem::Array<int> component_of_tdof(mfes.GetTrueVSize());
    mfem::Array<HYPRE_BigInt> nonmortar_of_tdof(mfes.GetTrueVSize());
    component_of_tdof = -1;
    nonmortar_of_tdof = -1;
    for (int node = 0; node < m_surface->GetNumNodes(); node++) {
        for (int c = 0; c < 3; c++) {
            const int t = mfes.GetLocalTDofNumber(m_surface->GetMultiplierVDof(node, c));
            if (t >= 0) {
                component_of_tdof[t] = c;
                nonmortar_of_tdof[t] = m_surface->GetVelocityTrueDof(node, c);
            }
        }
    }
    ac.row_activity.HostRead();
    ac.row_integrals.HostRead();
    mfem::Array<int> active;
    for (int t = 0; t < mfes.GetTrueVSize(); t++) {
        if (ac.row_activity(t) > 0.0) {
            active.Append(t);
        }
    }
    std::unique_ptr<mfem::HypreParMatrix> S = RowSelection(
        m_comm, active, mfes.GetMyTDofOffset(), mfes.GlobalTrueVSize(), mfes.GetTrueDofOffsets());
    {
        // Drop the round-off: on matching faces the dual basis makes A^m equal to D, so a row's
        // other mortar entries are 1e-17 of its own, yet every stored entry costs fill in the
        // products built from C (the condensed matrix, K_gamma). A row's entries are integrals of
        // the same kind, so a cut relative to the row's largest entry does not depend on units.
        std::unique_ptr<mfem::HypreParMatrix> C_rows(mfem::ParMult(S.get(), ac.C.get(), true));
        m_C_e = DropEntriesRelativeToRow(*C_rows, ROUND_OFF_TOLERANCE);
    }
    m_row_tdofs = active;
    {
        mfem::Array<HYPRE_BigInt> row_nonmortar_tdofs(active.Size());
        for (int r = 0; r < active.Size(); r++) {
            row_nonmortar_tdofs[r] = nonmortar_of_tdof[active[r]];
        }
        m_row_nonmortar_tdofs = row_nonmortar_tdofs;
    }
    m_row_integrals.SetSize(active.Size());
    m_row_component.SetSize(active.Size());
    {
        // Host writes through HostWrite(): both arrays are read on the device (RightHandSide), and
        // a reassembly after a mask change must not leave a stale device copy behind
        double* integrals_h = m_row_integrals.HostWrite();
        int* component_h = m_row_component.HostWrite();
        const double* row_integrals_l = ac.row_integrals.HostRead();
        for (int r = 0; r < active.Size(); r++) {
            integrals_h[r] = row_integrals_l[active[r]];
            component_h[r] = component_of_tdof[active[r]];
            MFEM_VERIFY(component_h[r] >= 0, "Constraint row without a velocity component");
        }
    }

    // Corners: scan this rank's velocity nodes (the owner of a corner true DOF need not hold a
    // boundary element at that corner, so the surface nodes are not enough). The member arrays
    // are built as fresh local arrays and then assigned to the emptied members (see below).
    mfem::Array<int> corner_tdofs;
    for (auto& corner : m_reference_corner_vdofs) {
        corner = {-1, -1, -1};
    }
    // Rigid rotations the corner pins and the constraint leave free (theory manual §12.3). The
    // rotation about axis a, w_a(x) = e_a x (x - x_0) with x_0 the anchor, moves only the two other
    // components b and c. It is held when
    //  - b or c is periodic on some face pair: then every corner is pinned in that component, and
    //    the rotation moves it at the corners away from the axis; or
    //  - another BC table fixes a DOF where w_a is non-zero (e.g. v_y on the faces z = z_min and
    //    z_max: the face z = z_max holds the rotation about x, the face z = z_min alone does not).
    // A free rotation gets one extra pin: component c at the corner one box length from the anchor
    // along b (where w_a moves c), set to the affine value like every corner pin. Components
    // without periodicity have no constraint rows, so the extra pin never conflicts with C.
    std::array<int, 3> rotation_held = {0, 0, 0};
    for (int axis = 0; axis < 3; axis++) {
        for (int c : PeriodicBox::OtherAxes(axis)) {
            if (m_mask.face_pair[0][c] || m_mask.face_pair[1][c] || m_mask.face_pair[2][c]) {
                rotation_held[axis] = 1;
            }
        }
    }
    {
        // Reference position of every true DOF's node (true vector of the coordinates)
        mfem::Vector X_true(m_velocity_fes.GetTrueVSize());
        m_ref_coords.GetTrueDofs(X_true);
        const double* X_h = X_true.HostRead();
        const int num_nodes = m_velocity_fes.GetTrueVSize() / 3;
        const bool by_nodes = m_velocity_fes.GetOrdering() == mfem::Ordering::byNODES;
        auto true_dof = [&](int node, int c) {
            return by_nodes ? c * num_nodes + node : 3 * node + c;
        };
        const int* other_h = m_other_essential_tdofs.HostRead();
        for (int i = 0; i < m_other_essential_tdofs.Size(); i++) {
            const int t = other_h[i];
            const int c = by_nodes ? t / num_nodes : t % 3;
            const int node = by_nodes ? t % num_nodes : t / 3;
            double r[3];
            for (int d = 0; d < 3; d++) {
                r[d] = X_h[true_dof(node, d)] - m_box->GetLower(d);
            }
            for (int axis = 0; axis < 3; axis++) {
                if (axis == c) {
                    continue;
                }
                // (e_axis x r)_c = eps(c, axis, k) r_k with k the remaining axis
                const int k = 3 - axis - c;
                const double sign = ((c + 1) % 3 == axis) ? 1.0 : -1.0;
                if (std::abs(sign * r[k]) > m_box->GetTolerance()) {
                    rotation_held[axis] = 1;
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, rotation_held.data(), 3, MPI_INT, MPI_MAX, m_comm);
    }
    // rotation_pin[corner][c]: extra pin of component c at that corner
    std::array<std::array<bool, 3>, 8> rotation_pin{};
    m_num_rotation_pins = 0;
    for (int axis = 0; axis < 3; axis++) {
        const auto other = PeriodicBox::OtherAxes(axis);
        if (!rotation_held[axis]) {
            const int corner = 1 << other[0]; // the anchor + L along other[0]
            rotation_pin[corner][other[1]] = true;
            m_num_rotation_pins++;
        }
    }

    // Host pointer taken here, after every device use of the coordinates above
    const double* ref_h = m_ref_coords.HostRead();
    for (int node = 0; node < m_velocity_fes.GetNDofs(); node++) {
        double X[3];
        for (int c = 0; c < 3; c++) {
            X[c] = ref_h[m_velocity_fes.DofToVDof(node, c)];
        }
        const BoxLocation loc = m_box->Locate(X);
        if (loc.NumFaces() != 3) {
            continue;
        }
        const int corner = PeriodicBox::CornerIndex(loc.side[0], loc.side[1], loc.side[2]);
        // The anchor and the three corners one box length away from it along each axis
        // 0: the anchor (corner 0); 1, 2, 3: the corners at +L_x, +L_y, +L_z (corners 1, 2, 4)
        const int reference_of_corner[8] = {0, 1, 2, -1, 3, -1, -1, -1};
        const int reference_index = reference_of_corner[corner];
        for (int c = 0; c < 3; c++) {
            const int vdof = m_velocity_fes.DofToVDof(node, c);
            const int t = m_velocity_fes.GetLocalTDofNumber(vdof);
            if (t < 0) {
                continue; // counted by the owner
            }
            if (reference_index >= 0) {
                m_reference_corner_vdofs[reference_index][c] = vdof;
            }
            if (m_mask.CornerPinned(corner, c) || rotation_pin[corner][c]) {
                corner_tdofs.Append(t);
            }
        }
    }
    corner_tdofs.Sort();
    mfem::Array<int> essential_tdofs(corner_tdofs);
    {
        const int* other_h = m_other_essential_tdofs.HostRead();
        for (int i = 0; i < m_other_essential_tdofs.Size(); i++) {
            essential_tdofs.Append(other_h[i]);
        }
    }
    essential_tdofs.Sort();
    essential_tdofs.Unique();
    mfem::Array<int> reference_corner_vdof_list(12);
    for (int i = 0; i < 4; i++) {
        for (int c = 0; c < 3; c++) {
            reference_corner_vdof_list[3 * i + c] = m_reference_corner_vdofs[i][c];
        }
    }
    // After the first assembly the members may be valid on the device (kernels and the device
    // elimination below read them). Array::operator= grows such an array with the device memory
    // type, which leaves it valid on the device only. Host readers must call HostRead(); emptying
    // the members first also keeps range-for readers safe (they come back valid on the host, as
    // after the first assembly).
    m_corner_tdofs.DeleteAll();
    m_essential_tdofs.DeleteAll();
    m_reference_corner_vdof_list.DeleteAll();
    m_corner_tdofs = corner_tdofs;
    m_essential_tdofs = essential_tdofs;
    m_reference_corner_vdof_list = reference_corner_vdof_list;

    // G_k = C X_k with all columns, then split C into C_e (corner columns removed) and C_c
    // EliminateCols takes the list of local column (true DOF) indices, not a marker
    m_C_c.reset(m_C_e->EliminateCols(m_essential_tdofs));
    mfem::ParGridFunction Xk(&m_velocity_fes);
    mfem::Vector Xk_true(m_velocity_fes.GetTrueVSize()), tmp(NumRows());
    for (int k = 0; k < 3; k++) {
        Xk.HostWrite();
        for (int node = 0; node < m_velocity_fes.GetNDofs(); node++) {
            // Relative to the box minimum: C kills constants, so G_k does not change, but large
            // absolute coordinates would cost digits
            const double x = ref_h[m_velocity_fes.DofToVDof(node, k)] - m_box->GetLower(k);
            for (int c = 0; c < 3; c++) {
                Xk(m_velocity_fes.DofToVDof(node, c)) = x;
            }
        }
        Xk.GetTrueDofs(Xk_true);
        m_G[k].SetSize(NumRows());
        m_G[k].UseDevice(true);
        Mult(Xk_true, m_G[k]);
    }

    long long counts[2] = {ac.num_extended_elements, ac.num_elements_without_multiplier};
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_LONG_LONG, MPI_SUM, m_comm);
    m_num_extended_elements = counts[0];
    m_num_elements_without_multiplier = counts[1];
    // Such an element would leave part of a face untested and make C depend on the partition (its
    // host is searched on its own rank only). Refuse rather than give partition-dependent results.
    MFEM_VERIFY(m_num_elements_without_multiplier == 0,
                "Periodic BCs: " << m_num_elements_without_multiplier
                                 << " boundary element(s) at a box edge or corner have every node "
                                    "constrained at a lower level and no neighbouring element of "
                                    "the same box face or edge (on any rank) with a node that "
                                    "keeps its multiplier. Use a finer boundary mesh.");
}

void PeriodicConstraints::Mult(const mfem::Vector& v, mfem::Vector& Cv) const {
    m_C_e->Mult(v, Cv);
    m_C_c->Mult(1.0, v, 1.0, Cv);
}

void PeriodicConstraints::RightHandSide(const mfem::DenseMatrix& F_bar_dot, mfem::Vector& g) const {
    g.SetSize(NumRows());
    g.UseDevice(true);
    double F[9];
    for (int c = 0; c < 3; c++) {
        for (int k = 0; k < 3; k++) {
            F[3 * c + k] = F_bar_dot(c, k);
        }
    }
    const auto G0 = m_G[0].Read();
    const auto G1 = m_G[1].Read();
    const auto G2 = m_G[2].Read();
    const auto comp = m_row_component.Read();
    auto out = g.Write();
    mfem::forall(NumRows(), [=] MFEM_HOST_DEVICE(int r) {
        const int c = comp[r];
        out[r] = F[3 * c] * G0[r] + F[3 * c + 1] * G1[r] + F[3 * c + 2] * G2[r];
    });
}

void PeriodicConstraints::MacroscopicDeformationGradient(
    const mfem::ParGridFunction& current_coords,
    mfem::DenseMatrix& F_bar,
    mfem::Vector* anchor) const {
    // x[corner][comp]: gathered on the device (12 values), summed over the owners of each corner
    m_corner_values.SetSize(12);
    m_corner_values.UseDevice(true);
    {
        const auto idx = m_reference_corner_vdof_list.Read();
        const auto x = current_coords.Read();
        auto out = m_corner_values.Write();
        mfem::forall(12, [=] MFEM_HOST_DEVICE(int k) {
            out[k] = idx[k] >= 0 ? x[idx[k]] : 0.0;
        });
    }
    double x[12];
    const double* h = m_corner_values.HostRead();
    std::copy(h, h + 12, x);
    MPI_Allreduce(MPI_IN_PLACE, x, 12, MPI_DOUBLE, MPI_SUM, m_comm);
    F_bar.SetSize(3);
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 3; c++) {
            F_bar(c, k) = (x[3 * (k + 1) + c] - x[c]) / m_box->GetLength(k);
        }
    }
    if (anchor) {
        anchor->SetSize(3);
        std::copy(x, x + 3, anchor->HostWrite());
    }
}

std::size_t PeriodicConstraints::MemoryBytes() const {
    std::size_t bytes = MatrixBytes(m_C_e.get()) + MatrixBytes(m_C_c.get()) +
                        VectorBytes(m_row_integrals) + VectorBytes(m_corner_values) +
                        m_row_component.MemoryUsage() + m_row_nonmortar_tdofs.MemoryUsage() +
                        m_corner_tdofs.MemoryUsage() + m_other_essential_tdofs.MemoryUsage() +
                        m_essential_tdofs.MemoryUsage() + m_row_tdofs.MemoryUsage() +
                        m_reference_corner_vdof_list.MemoryUsage() + m_surface->MemoryBytes();
    for (const mfem::Vector& G : m_G) {
        bytes += VectorBytes(G);
    }
    if (m_integrals) {
        bytes += exaconstit::periodic::MemoryBytes(*m_integrals);
    }
    return bytes;
}

} // namespace exaconstit::periodic
