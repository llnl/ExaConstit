#include "periodic_bcs/periodic_surface.hpp"

#include "utilities/mechanics_log.hpp"

#include <algorithm>
#include <cmath>

#include "periodic_bcs/plane_element_map.hpp"

namespace exaconstit::periodic {

namespace {

/// Box edge containing both end points, or -1 if the segment between them is not on a box edge
int BoxEdgeOfSegment(const BoxLocation& a, const BoxLocation& b) {
    // A box edge parallel to `axis` is where the two other coordinates sit at a box bound. Both end
    // points must share those two bounds; the segment then runs along `axis`.
    int num_shared = 0;
    int free_axis = -1;
    for (int d = 0; d < 3; d++) {
        if (a.side[d] >= 0 && a.side[d] == b.side[d]) {
            num_shared++;
        } else {
            free_axis = d;
        }
    }
    if (num_shared != 2) {
        return -1;
    }
    const auto other = PeriodicBox::OtherAxes(free_axis);
    return PeriodicBox::EdgeIndex(free_axis, a.side[other[0]], a.side[other[1]]);
}

/// Box face containing all the given points, or -1
int BoxFaceOfElement(const std::vector<const BoxLocation*>& locations) {
    for (int axis = 0; axis < 3; axis++) {
        for (int side = 0; side < 2; side++) {
            bool all_on = true;
            for (const BoxLocation* loc : locations) {
                all_on = all_on && loc->side[axis] == side;
            }
            if (all_on) {
                return PeriodicBox::FaceIndex(axis, side);
            }
        }
    }
    return -1;
}

} // namespace

void PeriodicSurface::CheckVertexNodeNumbering(mfem::ParMesh& linear_mesh, double tol) const {
    // Vertex v of the linear surface mesh must be order-p node v. Both positions below come from
    // the submesh's own (current) geometry, so the check also holds after a restart, when the mesh
    // no longer has the reference shape: the order-p node positions are the coordinate functions
    // interpolated at the nodes of the scalar order-p space, the vertex positions are those of the
    // linear mesh. Local work only, O(surface nodes on this rank).
    mfem::ParFiniteElementSpace scalar_fes(m_submesh.get(), m_fec.get());
    double max_err = 0.0;
    for (int d = 0; d < 3; d++) {
        mfem::ParGridFunction xd(&scalar_fes);
        mfem::FunctionCoefficient component([&](const mfem::Vector& x) {
            return x(d);
        });
        xd.ProjectCoefficient(component);
        for (int v = 0; v < linear_mesh.GetNV(); v++) {
            max_err = std::max(max_err, std::abs(linear_mesh.GetVertex(v)[d] - xd(v)));
        }
    }
    MFEM_VERIFY(max_err <= tol,
                "Periodic surface: linear mesh vertices are not numbered like the order-p nodes "
                "(largest position difference "
                    << max_err << "); the MFEM LOR or submesh numbering has changed");
}

PeriodicSurface::PeriodicSurface(const PeriodicBox& box,
                                 mfem::ParFiniteElementSpace& velocity_fes,
                                 const mfem::ParGridFunction& ref_coords) {
    CALI_CXX_MARK_SCOPE("periodic_surface_setup");
    mfem::ParMesh& mesh = *velocity_fes.GetParMesh();
    const int order = velocity_fes.GetMaxElementOrder();
    m_order = order;
    MFEM_VERIFY(velocity_fes.GetVDim() == 3,
                "Periodic boundary conditions need a 3D velocity space");
    // The surface nodes are the velocity nodes, and at order p >= 2 the LOR vertices: both need a
    // nodal basis on MFEM's default Gauss-Lobatto points (also the multiplier space's below)
    const auto* velocity_fec = dynamic_cast<const mfem::H1_FECollection*>(velocity_fes.FEColl());
    MFEM_VERIFY(velocity_fec != nullptr &&
                    velocity_fec->GetBasisType() == mfem::BasisType::GaussLobatto,
                "Periodic boundary conditions need an H1 velocity space with the Gauss-Lobatto "
                "nodal basis");

    // Boundary submesh over every boundary attribute in use (PeriodicBox has checked that each lies
    // on a box face). A ParMesh's bdr_attributes is the same global list on every rank.
    mfem::Array<int> attributes;
    for (int a : mesh.bdr_attributes) {
        if (box.GetFaceOfAttribute(a) >= 0) {
            attributes.Append(a);
        }
    }
    m_submesh = std::make_unique<mfem::ParSubMesh>(
        mfem::ParSubMesh::CreateFromBoundary(mesh, attributes));

    m_fec = std::make_unique<mfem::H1_FECollection>(order, m_submesh->Dimension());
    m_multiplier_fes = std::make_unique<mfem::ParFiniteElementSpace>(
        m_submesh.get(), m_fec.get(), 3, velocity_fes.GetOrdering());

    // Surface node -> velocity vdof, through MFEM's submesh map (exact, no coordinate matching)
    mfem::Array<int> sub_to_parent;
    mfem::SubMeshUtils::BuildVdofToVdofMap(*m_multiplier_fes,
                                           velocity_fes,
                                           m_submesh->GetFrom(),
                                           m_submesh->GetParentElementIDMap(),
                                           sub_to_parent);
    const mfem::ParFiniteElementSpace& coord_fes = *ref_coords.ParFESpace();
    MFEM_VERIFY(coord_fes.GetNDofs() == velocity_fes.GetNDofs() &&
                    coord_fes.GetOrdering() == velocity_fes.GetOrdering(),
                "Periodic boundary conditions expect the reference coordinates on the velocity "
                "space's nodes");
    ref_coords.HostRead();

    const int num_nodes = m_multiplier_fes->GetNDofs();
    m_node_coords.resize(3 * static_cast<size_t>(num_nodes));
    m_node_velocity_tdof.resize(3 * static_cast<size_t>(num_nodes));
    m_node_velocity_vdof.resize(3 * static_cast<size_t>(num_nodes));
    m_node_location.resize(num_nodes);
    for (int node = 0; node < num_nodes; node++) {
        for (int c = 0; c < 3; c++) {
            const int parent_vdof = sub_to_parent[m_multiplier_fes->DofToVDof(node, c)];
            MFEM_VERIFY(parent_vdof >= 0, "Unexpected signed vdof in an H1 submesh map");
            m_node_coords[3 * node + c] = ref_coords(parent_vdof);
            m_node_velocity_tdof[3 * node + c] = velocity_fes.GetGlobalTDofNumber(parent_vdof);
            m_node_velocity_vdof[3 * node + c] = parent_vdof;
        }
        m_node_location[node] = box.Locate(&m_node_coords[3 * node]);
    }

    // The linear surface mesh: the submesh itself for p = 1, its LOR mesh for p >= 2. In both, the
    // vertex index of a mesh vertex is the surface node index (for the LOR mesh MFEM keeps the
    // order-p numbering, LORBase::ConstructDofPermutation).
    mfem::ParMesh* linear_mesh = m_submesh.get();
    if (order > 1) {
        m_scalar_fes = std::make_unique<mfem::ParFiniteElementSpace>(m_submesh.get(), m_fec.get());
        m_lor = std::make_unique<mfem::ParLORDiscretization>(*m_scalar_fes);
        linear_mesh = m_lor->GetParFESpace().GetParMesh();
        MFEM_VERIFY(m_lor->GetParFESpace().GetNDofs() == num_nodes,
                    "LOR boundary mesh does not number its vertices like the order-p nodes");
    }
    MFEM_VERIFY(linear_mesh->GetNV() == num_nodes,
                "Surface mesh vertices do not match the multiplier space nodes");
    CheckVertexNodeNumbering(*linear_mesh, box.GetTolerance());

    // Face elements
    mfem::Array<int> v;
    std::vector<const BoxLocation*> locs;
    for (int e = 0; e < linear_mesh->GetNE(); e++) {
        linear_mesh->GetElementVertices(e, v);
        SurfaceElement element;
        element.geom = linear_mesh->GetElementGeometry(e);
        locs.clear();
        for (int k = 0; k < v.Size(); k++) {
            element.nodes[k] = v[k];
            element.on_lower_entity[k] = m_node_location[v[k]].NumFaces() >= 2;
            locs.push_back(&m_node_location[v[k]]);
        }
        element.entity = BoxFaceOfElement(locs);
        MFEM_VERIFY(element.entity >= 0,
                    "Boundary element " << e << " is not on a single box face");
        m_face_elements.push_back(element);
    }

    BuildFaceParents(box.GetTolerance());

    // Box-edge segments: mesh edges with both ends on the same box edge, kept by the rank that
    // owns the edge (not shared, or owner of its group of sharing ranks).
    std::vector<bool> owned(linear_mesh->GetNEdges(), true);
    for (int g = 1; g < linear_mesh->GetNGroups(); g++) {
        if (linear_mesh->gtopo.IAmMaster(g)) {
            continue;
        }
        for (int i = 0; i < linear_mesh->GroupNEdges(g); i++) {
            owned[linear_mesh->GroupEdge(g, i)] = false;
        }
    }
    for (int e = 0; e < linear_mesh->GetNEdges(); e++) {
        if (!owned[e]) {
            continue;
        }
        linear_mesh->GetEdgeVertices(e, v);
        const int box_edge = BoxEdgeOfSegment(m_node_location[v[0]], m_node_location[v[1]]);
        if (box_edge < 0) {
            continue;
        }
        SurfaceElement segment;
        segment.geom = mfem::Geometry::SEGMENT;
        segment.entity = box_edge;
        for (int k = 0; k < 2; k++) {
            segment.nodes[k] = v[k];
            segment.on_lower_entity[k] = m_node_location[v[k]].NumFaces() == 3;
        }
        m_edge_segments.push_back(segment);
    }
}

void PeriodicSurface::BuildFaceParents(double tol) {
    const int order = m_order;
    const int num_sub = order * order; // linear elements per parent (LOR: p per direction)
    MFEM_VERIFY(static_cast<int>(m_face_elements.size()) == m_submesh->GetNE() * num_sub,
                "Periodic surface: unexpected number of linear face elements per order-"
                    << order << " element");

    // Which local nodes carry a multiplier of the partition of unity: those whose order-p shape
    // function has a positive integral over the reference element (theory manual §9.7)
    for (const mfem::Geometry::Type geom : {mfem::Geometry::TRIANGLE, mfem::Geometry::SQUARE}) {
        const mfem::FiniteElement& fe = *m_fec->FiniteElementForGeometry(geom);
        if (order == 1) {
            m_unity_nodes[geom].assign(fe.GetDof(), true);
            continue;
        }
        const mfem::IntegrationRule& ir = mfem::IntRules.Get(geom, 2 * order);
        mfem::Vector N(fe.GetDof()), integral(fe.GetDof());
        integral = 0.0;
        for (int q = 0; q < ir.GetNPoints(); q++) {
            fe.CalcShape(ir.IntPoint(q), N);
            integral.Add(ir.IntPoint(q).weight, N);
        }
        const double volume = mfem::Geometry::Volume[geom];
        m_unity_nodes[geom].resize(fe.GetDof());
        for (int k = 0; k < fe.GetDof(); k++) {
            MFEM_VERIFY(integral(k) > -ZERO_SHAPE_INTEGRAL * volume,
                        "Periodic boundary conditions: the order-"
                            << order << " " << mfem::Geometry::Name[geom]
                            << " has a shape function with a negative integral; its multipliers "
                               "are not supported");
            m_unity_nodes[geom][k] = integral(k) > ZERO_SHAPE_INTEGRAL * volume;
        }
    }

    // The parents and the position of each linear element's vertices in them. For p >= 2 MFEM's
    // LOR mesh lists the p^2 refined elements of each order-p element one after the other
    // (Mesh::MakeRefined); checked below through the vertices.
    m_face_parents.resize(m_submesh->GetNE());
    mfem::Array<int> dofs;
    // counts[0]: non-multilinear parents; counts[1 + 2 face], counts[2 + 2 face]: triangles and
    // quadrilaterals on each box face
    long long counts[13] = {};
    for (int e = 0; e < m_submesh->GetNE(); e++) {
        SurfaceParent& parent = m_face_parents[e];
        parent.geom = m_submesh->GetElementGeometry(e);
        if (order == 1) {
            const SurfaceElement& element = m_face_elements[e];
            const int nv = mfem::Geometry::NumVerts[element.geom];
            parent.nodes.assign(element.nodes.begin(), element.nodes.begin() + nv);
        } else {
            m_scalar_fes->GetElementDofs(e, dofs);
            parent.nodes.assign(dofs.begin(), dofs.end());
        }
        parent.on_lower_entity.resize(parent.nodes.size());
        for (size_t k = 0; k < parent.nodes.size(); k++) {
            parent.on_lower_entity[k] = m_node_location[parent.nodes[k]].NumFaces() >= 2;
        }
        for (int j = 0; j < num_sub; j++) {
            const int sub = e * num_sub + j;
            SurfaceElement& element = m_face_elements[sub];
            MFEM_VERIFY(j == 0 || element.entity == parent.entity,
                        "Periodic surface: an order-" << order
                                                      << " face element spans two box faces");
            parent.entity = element.entity;
            parent.sub_elements.push_back(sub);
            element.parent = e;
            for (int k = 0; k < mfem::Geometry::NumVerts[element.geom]; k++) {
                const auto it = std::find(
                    parent.nodes.begin(), parent.nodes.end(), element.nodes[k]);
                MFEM_VERIFY(it != parent.nodes.end(),
                            "Periodic surface: a refined boundary element is not inside its "
                            "order-"
                                << order << " element; the MFEM LOR element order has changed");
                element.parent_local[k] = static_cast<int>(it - parent.nodes.begin());
            }
        }
        if (order > 1 && !IsMultilinear(parent, tol)) {
            counts[0]++;
        }
        counts[(parent.geom == mfem::Geometry::TRIANGLE ? 1 : 2) + 2 * parent.entity]++;
    }
    MPI_Allreduce(MPI_IN_PLACE, counts, 13, MPI_LONG_LONG, MPI_SUM, m_submesh->GetComm());
    m_num_non_multilinear_parents = counts[0];
    for (int f = 0; f < 6 && order > 1; f++) {
        m_num_mixed_faces += counts[1 + 2 * f] > 0 && counts[2 + 2 * f] > 0;
    }
}

bool PeriodicSurface::IsMultilinear(const SurfaceParent& parent, double tol) const {
    const mfem::FiniteElement& fe = *m_fec->FiniteElementForGeometry(parent.geom);
    const mfem::FiniteElement& linear = LinearFaceElement(parent.geom);
    const int nv = mfem::Geometry::NumVerts[parent.geom];
    mfem::Vector N(nv);
    for (int k = nv; k < fe.GetDof(); k++) {
        linear.CalcShape(fe.GetNodes().IntPoint(k), N);
        for (int d = 0; d < 3; d++) {
            double x = 0.0;
            for (int v = 0; v < nv; v++) {
                x += N(v) * GetNodeCoordinate(parent.nodes[v], d);
            }
            if (std::abs(x - GetNodeCoordinate(parent.nodes[k], d)) > tol) {
                return false;
            }
        }
    }
    return true;
}

std::size_t PeriodicSurface::MemoryBytes() const {
    std::size_t bytes = m_node_coords.capacity() * sizeof(double) +
                        m_node_velocity_tdof.capacity() * sizeof(HYPRE_BigInt) +
                        m_node_velocity_vdof.capacity() * sizeof(int) +
                        m_node_location.capacity() * sizeof(BoxLocation) +
                        (m_face_elements.capacity() + m_edge_segments.capacity()) *
                            sizeof(SurfaceElement) +
                        m_face_parents.capacity() * sizeof(SurfaceParent);
    for (const SurfaceParent& parent : m_face_parents) {
        bytes += (parent.nodes.capacity() + parent.sub_elements.capacity()) * sizeof(int) +
                 parent.on_lower_entity.capacity() / 8;
    }
    return bytes;
}

} // namespace exaconstit::periodic
