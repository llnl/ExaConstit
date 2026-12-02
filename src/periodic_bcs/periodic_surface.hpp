#pragma once

#include "mfem.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "periodic_bcs/periodic_box.hpp"

/**
 * @file periodic_surface.hpp
 * @brief The boundary of the box RVE as linear elements, with the multiplier space and the index
 *        maps to the velocity space
 *
 * The mortar constraints are integrated element by element over the box boundary. This class
 * provides everything that integration needs, built only from MFEM's own maps (no coordinate
 * matching):
 * - the boundary submesh, `mfem::ParSubMesh::CreateFromBoundary` over the box faces;
 * - the multiplier space: a vector H1 space of the velocity space's order p on that submesh. Its
 *   true DOFs are the rows of the constraint matrix C, owned by MFEM's owner of each boundary node,
 *   which is also the owner of the node's velocity true DOF (MFEM's submesh and parent spaces
 *   agree on the owners of shared nodes, checked at 1-4 ranks on hex and tet meshes when this
 *   code was designed);
 * - for p >= 2, the low-order refined (LOR) submesh: each boundary element split into p^2 (p per
 *   direction) linear elements whose vertices are exactly the order-p nodes (theory manual
 *   `doc/periodic_bcs_theory.md`, §9.1). For H1, MFEM numbers the LOR vertices like the order-p
 *   nodes, so a LOR vertex index is directly a node index of the multiplier space. Only the LOR
 * mesh topology is used; ownership of shared nodes always comes from the order-p space (the LOR
 * mesh may choose other owners);
 * - the order-p face elements (parents) with all their nodes, and for each linear face element
 *   its parent: at p >= 2 the multipliers are defined per parent (theory manual §9.7);
 * - the linear surface elements (the submesh elements for p = 1, the LOR elements for p >= 2) on
 * the box faces, and the segments of their edges that lie on the box edges, each segment kept by
 * one rank only;
 * - for every surface node: its reference coordinates and, per velocity component, the global true
 *   DOF of the velocity space at the same node.
 *
 * Everything is rank-local and proportional to this rank's share of the boundary. Ranks without
 * boundary elements hold empty lists. Construction is collective (MFEM builds the submesh and its
 * spaces collectively).
 *
 * Geometry comes from the reference coordinates (SimulationState::GetRefCoords()). The submesh
 * vertices are never used: after a restart they hold the current configuration.
 */

namespace exaconstit::periodic {

/**
 * @brief One linear element of the periodic surface: a face element (triangle or square) or a
 *        segment of a box edge
 */
struct SurfaceElement {
    /// mfem::Geometry::TRIANGLE, SQUARE (face elements) or SEGMENT (box-edge segments)
    mfem::Geometry::Type geom = mfem::Geometry::INVALID;
    /// Box face (PeriodicBox::FaceIndex) of a face element, box edge (PeriodicBox::EdgeIndex) of a
    /// segment
    int entity = -1;
    /// Surface nodes of the element's vertices, in MFEM's vertex order of the geometry
    std::array<int, 4> nodes = {-1, -1, -1, -1};
    /// on_lower_entity[k]: vertex k lies on a lower level of the box hierarchy (a box edge or
    /// corner for a face element, a box corner for a segment). Whether it actually loses its
    /// multiplier on this element depends on which lower-level constraints are active for each
    /// velocity component; the constraint assembly decides that.
    std::array<bool, 4> on_lower_entity = {false, false, false, false};
    /// Face elements: index of the order-p element (PeriodicSurface::GetFaceParents()) this linear
    /// element is part of; -1 for box-edge segments
    int parent = -1;
    /// Face elements: position of vertex k in the parent's node list (SurfaceParent::nodes)
    std::array<int, 4> parent_local = {-1, -1, -1, -1};
};

/**
 * @brief One order-p face element of the boundary submesh: the element on which the multipliers of
 *        its nodes are defined (theory manual `doc/periodic_bcs_theory.md`, §9.7)
 *
 * For p = 1 it is the linear face element itself. For p >= 2 it is split into the p^2 linear (LOR)
 * face elements listed in `sub_elements`, whose vertices are exactly its nodes.
 */
struct SurfaceParent {
    /// mfem::Geometry::TRIANGLE or SQUARE
    mfem::Geometry::Type geom = mfem::Geometry::INVALID;
    /// Box face (PeriodicBox::FaceIndex)
    int entity = -1;
    /// Surface nodes, in the DOF order of MFEM's order-p H1 element of the geometry
    /// (PeriodicSurface::GetParentElement())
    std::vector<int> nodes;
    /// on_lower_entity[k]: node k lies on a box edge or corner (as SurfaceElement::on_lower_entity)
    std::vector<bool> on_lower_entity;
    /// Indices of its linear face elements in PeriodicSurface::GetFaceElements()
    std::vector<int> sub_elements;
};

/**
 * @brief Periodic box boundary as linear surface elements, the multiplier space, and the maps from
 *        surface nodes to velocity true DOFs
 */
class PeriodicSurface {
public:
    /**
     * @brief Build the surface of the box (collective)
     *
     * @param box          Box geometry and boundary attributes
     * @param velocity_fes The velocity space (vector H1, order p, any ordering)
     * @param ref_coords   Reference nodal coordinates on the mesh's coordinate space
     */
    PeriodicSurface(const PeriodicBox& box,
                    mfem::ParFiniteElementSpace& velocity_fes,
                    const mfem::ParGridFunction& ref_coords);

    /// Vector H1 multiplier space on the boundary submesh; its true DOFs are the constraint rows
    mfem::ParFiniteElementSpace& GetMultiplierSpace() {
        return *m_multiplier_fes;
    }

    /// Number of surface nodes on this rank (scalar L-DOFs of the multiplier space)
    int GetNumNodes() const {
        return static_cast<int>(m_node_coords.size() / 3);
    }

    /// Reference coordinate `axis` of surface node `node`
    double GetNodeCoordinate(int node, int axis) const {
        return m_node_coords[3 * node + axis];
    }

    /// Pointer to the three reference coordinates of a surface node
    const double* GetNodeCoordinates(int node) const {
        return &m_node_coords[3 * node];
    }

    /// Global true DOF of velocity component `comp` at surface node `node`
    HYPRE_BigInt GetVelocityTrueDof(int node, int comp) const {
        return m_node_velocity_tdof[3 * node + comp];
    }

    /// Velocity space L-DOF (vdof) of component `comp` at surface node `node` (on this rank)
    int GetVelocityVDof(int node, int comp) const {
        return m_node_velocity_vdof[3 * node + comp];
    }

    /// Multiplier space L-DOF (vdof) of component `comp` at surface node `node`
    int GetMultiplierVDof(int node, int comp) const {
        return m_multiplier_fes->DofToVDof(node, comp);
    }

    /// Location of a surface node on the box (face, edge or corner)
    const BoxLocation& GetNodeLocation(int node) const {
        return m_node_location[node];
    }

    /// Linear face elements on this rank (all six faces)
    const std::vector<SurfaceElement>& GetFaceElements() const {
        return m_face_elements;
    }

    /// Box-edge segments kept by this rank (each segment of the global surface on one rank only)
    const std::vector<SurfaceElement>& GetEdgeSegments() const {
        return m_edge_segments;
    }

    /// Order of the velocity space (and of the parent face elements)
    int GetOrder() const {
        return m_order;
    }

    /// Order-p face elements on this rank (all six faces); for p = 1 one per linear face element,
    /// in the same order
    const std::vector<SurfaceParent>& GetFaceParents() const {
        return m_face_parents;
    }

    /// MFEM's order-p H1 element of a face geometry (TRIANGLE or SQUARE): the shape functions of
    /// the parents, in the order of SurfaceParent::nodes
    const mfem::FiniteElement& GetParentElement(mfem::Geometry::Type geom) const {
        return *m_fec->FiniteElementForGeometry(geom);
    }

    /**
     * @brief Whether local node k of a parent of geometry geom receives a share of a uniform
     *        traction, and so carries a multiplier of the partition of unity (theory manual §9.7)
     *
     * True when the integral of its order-p shape function over the reference element is positive
     * (every node for p = 1, every node of quadrilaterals); false when that integral is zero (the
     * vertices of the order-2 triangle). Orders whose shape functions have negative integrals are
     * rejected at construction.
     */
    bool IsUnityNode(mfem::Geometry::Type geom, int k) const {
        return m_unity_nodes[geom][k];
    }

    /// Order-p face elements, over all ranks, that are not the (bi)linear map of their vertices
    /// (nodes moved off their straight-sided positions): the constraint evaluates their shape
    /// functions as if they were, so the patch test is not exact on them (reported at setup)
    long long GetNumNonMultilinearParents() const {
        return m_num_non_multilinear_parents;
    }

    /// Box faces meshed with both triangles and quadrilaterals at order p >= 2. A node shared by
    /// the two is a unity node in one and not in the other, so no multiplier balances a uniform
    /// traction there and the patch test is not exact on that face (reported at setup)
    int GetNumMixedFaces() const {
        return m_num_mixed_faces;
    }

    /**
     * @brief Bytes of this rank's node and element lists (memory diagnostics)
     *
     * Counts the lists this class holds, all sized by the rank's surface nodes and elements. The
     * boundary submesh, its spaces and the LOR mesh belong to MFEM and are not counted; the memory
     * report bounds them from below by the growth of the peak memory during the setup.
     */
    std::size_t MemoryBytes() const;

private:
    /// Abort unless vertex v of the linear surface mesh is node v of the order-p space (MFEM's LOR
    /// and submesh numbering, relied on by every element of the surface)
    void CheckVertexNodeNumbering(mfem::ParMesh& linear_mesh, double tol) const;

    /// Build m_face_parents and the parent of every face element (after m_face_elements)
    void BuildFaceParents(double tol);

    /// Whether every node of an order-p parent sits where the (bi)linear map of its vertices puts
    /// its reference node (within tol), so that its order-p map is that (bi)linear map
    bool IsMultilinear(const SurfaceParent& parent, double tol) const;

    /// Shape integrals below this fraction of the reference element's size count as zero
    static constexpr double ZERO_SHAPE_INTEGRAL = 1.0e-10;

    /// Boundary submesh over the six box faces
    std::unique_ptr<mfem::ParSubMesh> m_submesh;
    /// Order-p H1 collection of the multiplier space
    std::unique_ptr<mfem::H1_FECollection> m_fec;
    /// Vector multiplier space (velocity order and ordering) on the submesh
    std::unique_ptr<mfem::ParFiniteElementSpace> m_multiplier_fes;
    /// Scalar order-p space on the submesh, only for building the LOR mesh (p >= 2)
    std::unique_ptr<mfem::ParFiniteElementSpace> m_scalar_fes;
    /// LOR discretization of m_scalar_fes (p >= 2); its mesh supplies the linear surface elements
    std::unique_ptr<mfem::ParLORDiscretization> m_lor;
    /// Reference coordinates of the surface nodes, 3 per node (size 3 x nodes on this rank)
    std::vector<double> m_node_coords;
    /// Velocity global true DOF per node and component (size 3 x nodes on this rank)
    std::vector<HYPRE_BigInt> m_node_velocity_tdof;
    /// Velocity L-DOF per node and component (size 3 x nodes on this rank)
    std::vector<int> m_node_velocity_vdof;
    /// Box location of each surface node (size: nodes on this rank)
    std::vector<BoxLocation> m_node_location;
    /// Linear face elements on this rank (size: local surface elements)
    std::vector<SurfaceElement> m_face_elements;
    /// Box-edge segments kept by this rank (size: local box-edge segments)
    std::vector<SurfaceElement> m_edge_segments;
    /// Velocity order p
    int m_order = 1;
    /// Order-p face elements on this rank (size: local boundary submesh elements)
    std::vector<SurfaceParent> m_face_parents;
    /// Per face geometry, per local node of its order-p element: IsUnityNode()
    std::array<std::vector<bool>, mfem::Geometry::NumGeom> m_unity_nodes;
    /// GetNumNonMultilinearParents()
    long long m_num_non_multilinear_parents = 0;
    /// GetNumMixedFaces()
    int m_num_mixed_faces = 0;
};

} // namespace exaconstit::periodic
