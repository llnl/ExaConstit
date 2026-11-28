#pragma once

#include "mfem.hpp"

#include <array>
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
 *   which is also the owner of the node's velocity true DOF (checked in the phase 0 spikes);
 * - for p >= 2, the low-order refined (LOR) submesh: each boundary element split into p^2 (p per
 *   direction) linear elements whose vertices are exactly the order-p nodes (theory manual
 *   `doc/periodic_bcs_theory.md`, §9.1). For H1, MFEM numbers the LOR vertices like the order-p
 *   nodes, so a LOR vertex index is directly a node index of the multiplier space. Only the LOR
 * mesh topology is used; ownership of shared nodes always comes from the order-p space (the LOR
 * mesh may choose other owners);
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

private:
    /// Abort unless vertex v of the linear surface mesh is node v of the order-p space (MFEM's LOR
    /// and submesh numbering, relied on by every element of the surface)
    void CheckVertexNodeNumbering(mfem::ParMesh& linear_mesh, double tol) const;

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
};

} // namespace exaconstit::periodic
