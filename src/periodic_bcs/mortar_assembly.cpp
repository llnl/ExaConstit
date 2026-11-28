#include "periodic_bcs/mortar_assembly.hpp"

#include "utilities/mechanics_log.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <vector>

#include "periodic_bcs/mortar_dual_basis.hpp"
#include "periodic_bcs/plane_polygon.hpp"
#include "periodic_bcs/sparse_exchange.hpp"

namespace exaconstit::periodic {

namespace {

/// Quadrature degree of the element mass matrices (whole non-mortar element)
constexpr int MASS_QUADRATURE_ORDER = 6;
/// Quadrature degree of the shape coupling B on each overlap triangle or interval
constexpr int OVERLAP_QUADRATURE_ORDER = 8;

/// One entry of the local constraint matrix: (multiplier L-DOF, velocity global true DOF, value)
struct Entry {
    int row;
    HYPRE_BigInt col;
    double value;
};

/**
 * @brief An all-dropped element (component c) whose host is not on this rank (see EmitRows)
 *
 * Its row entries are kept until the neighbour ranks have proposed a host
 * (ResolveRemoteHosts); they then go to the host's multiplier row on whichever rank owns it.
 */
struct PendingExtension {
    int element;   ///< Index in the face or edge-segment list
    bool is_face;  ///< Face element (true) or box-edge segment (false)
    int entity;    ///< Box face or edge of the element
    int component; ///< Velocity component c
    double centroid[3];
    double size; ///< Element diameter (sets the node matching tolerance)
    std::vector<int> nodes;
    double row_integral = 0.0;
    std::vector<std::pair<HYPRE_BigInt, double>> columns;
};

/// MFEM's linear element of a face geometry (shared, never modified)
const mfem::FiniteElement& LinearFaceElement(mfem::Geometry::Type geom) {
    static const mfem::Linear2DFiniteElement triangle;
    static const mfem::BiLinear2DFiniteElement square;
    MFEM_VERIFY(geom == mfem::Geometry::TRIANGLE || geom == mfem::Geometry::SQUARE,
                "Mortar assembly: unsupported face geometry " << geom);
    return geom == mfem::Geometry::TRIANGLE ? static_cast<const mfem::FiniteElement&>(triangle)
                                            : static_cast<const mfem::FiniteElement&>(square);
}

/// Map of a face element in the plane of its face pair, with its inverse
class PlaneElementMap {
public:
    PlaneElementMap(mfem::Geometry::Type geom, const std::array<std::array<double, 2>, 4>& pts)
        : m_fe(LinearFaceElement(geom)), m_inverse(&m_trans) {
        const int nv = m_fe.GetDof();
        mfem::DenseMatrix point_mat(2, nv);
        for (int k = 0; k < nv; k++) {
            point_mat(0, k) = pts[k][0];
            point_mat(1, k) = pts[k][1];
        }
        m_trans.SetFE(&m_fe);
        m_trans.SetPointMat(point_mat);
        m_inverse.SetPhysicalRelTol(1.0e-15);
        m_inverse.SetReferenceTol(1.0e-15);
    }

    /// Reference coordinates of a point of the plane
    mfem::IntegrationPoint ReferencePoint(double x, double y) {
        mfem::Vector pt({x, y});
        mfem::IntegrationPoint ip;
        const int result = m_inverse.Transform(pt, ip);
        MFEM_VERIFY(result != mfem::InverseElementTransformation::Unknown,
                    "Mortar assembly: could not invert a face element map");
        return ip;
    }

    const mfem::FiniteElement& Element() const {
        return m_fe;
    }

    mfem::IsoparametricTransformation& Transformation() {
        return m_trans;
    }

private:
    const mfem::FiniteElement& m_fe;
    mfem::IsoparametricTransformation m_trans;
    mfem::InverseElementTransformation m_inverse;
};

/// M^E, s and B of one non-mortar face element
ElementIntegrals IntegrateFace(const PeriodicSurface& surface,
                               const SurfaceElement& e,
                               const std::vector<MortarPartner>& partners) {
    const int axis = e.entity / 2;
    const int nv = mfem::Geometry::NumVerts[e.geom];
    std::array<std::array<double, 2>, 4> pts{};
    for (int k = 0; k < nv; k++) {
        pts[k] = PlaneCoordinates(surface.GetNodeCoordinates(e.nodes[k]), false, axis);
    }
    PlaneElementMap nonmortar(e.geom, pts);
    ElementIntegrals I;
    I.num_nodes = nv;
    mfem::Vector N(nv);

    const mfem::IntegrationRule& ir = mfem::IntRules.Get(e.geom, MASS_QUADRATURE_ORDER);
    for (int q = 0; q < ir.GetNPoints(); q++) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        nonmortar.Transformation().SetIntPoint(&ip);
        // |det J|: projected into the face plane an element may be clockwise
        const double w = ip.weight * std::abs(nonmortar.Transformation().Weight());
        nonmortar.Element().CalcShape(ip, N);
        for (int k = 0; k < nv; k++) {
            I.lumped[k] += w * N(k);
            for (int j = 0; j < nv; j++) {
                I.mass[k * MAX_DUAL_NODES + j] += w * N(k) * N(j);
            }
        }
    }

    const mfem::IntegrationRule& tri_rule = mfem::IntRules.Get(mfem::Geometry::TRIANGLE,
                                                               OVERLAP_QUADRATURE_ORDER);
    for (const MortarPartner& partner : partners) {
        const int nvm = mfem::Geometry::NumVerts[partner.geom];
        PlaneElementMap mortar(partner.geom, partner.plane_coords);
        mfem::Vector Nm(nvm);
        Block B{};
        const auto overlap = OverlapPolygon(pts, nv, partner.plane_coords, nvm);
        // Fan triangulation of the convex overlap polygon from its first vertex
        for (size_t t = 1; t + 1 < overlap.size(); t++) {
            const auto& q0 = overlap[0];
            const auto& q1 = overlap[t];
            const auto& q2 = overlap[t + 1];
            const double e1x = q1[0] - q0[0], e1y = q1[1] - q0[1];
            const double e2x = q2[0] - q0[0], e2y = q2[1] - q0[1];
            const double jac = std::abs(e1x * e2y - e1y * e2x); // twice the triangle area
            if (jac <= 0.0) {
                continue;
            }
            for (int q = 0; q < tri_rule.GetNPoints(); q++) {
                const mfem::IntegrationPoint& tip = tri_rule.IntPoint(q);
                const double x = q0[0] + tip.x * e1x + tip.y * e2x;
                const double y = q0[1] + tip.x * e1y + tip.y * e2y;
                const double w = tip.weight * jac;
                nonmortar.Element().CalcShape(nonmortar.ReferencePoint(x, y), N);
                mortar.Element().CalcShape(mortar.ReferencePoint(x, y), Nm);
                for (int k = 0; k < nv; k++) {
                    for (int l = 0; l < nvm; l++) {
                        B[k * MAX_DUAL_NODES + l] += w * N(k) * Nm(l);
                    }
                }
            }
        }
        I.coupling.push_back(B);
        I.partner_nodes.push_back(nvm);
    }
    return I;
}

/// M^E, s and B of one non-mortar box-edge segment
ElementIntegrals IntegrateSegment(const PeriodicSurface& surface,
                                  const SurfaceElement& s,
                                  const std::vector<MortarPartner>& partners) {
    const int axis = s.entity / 4;
    // Segment parameter xi in [0, 1] from vertex 0 (at a0) to vertex 1 (at a1)
    const double a0 = surface.GetNodeCoordinate(s.nodes[0], axis);
    const double a1 = surface.GetNodeCoordinate(s.nodes[1], axis);
    auto shapes = [](double xi, double* N) {
        N[0] = 1.0 - xi;
        N[1] = xi;
    };
    ElementIntegrals I;
    I.num_nodes = 2;
    double N[2], Nm[2];

    const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::SEGMENT,
                                                         MASS_QUADRATURE_ORDER);
    for (int q = 0; q < ir.GetNPoints(); q++) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        shapes(ip.x, N);
        const double w = ip.weight * std::abs(a1 - a0);
        for (int k = 0; k < 2; k++) {
            I.lumped[k] += w * N[k];
            for (int j = 0; j < 2; j++) {
                I.mass[k * MAX_DUAL_NODES + j] += w * N[k] * N[j];
            }
        }
    }

    const mfem::IntegrationRule& seg_rule = mfem::IntRules.Get(mfem::Geometry::SEGMENT,
                                                               OVERLAP_QUADRATURE_ORDER);
    for (const MortarPartner& partner : partners) {
        const double b0 = partner.plane_coords[0][0];
        const double b1 = partner.plane_coords[1][0];
        const double lo = std::max(std::min(a0, a1), std::min(b0, b1));
        const double hi = std::min(std::max(a0, a1), std::max(b0, b1));
        Block B{};
        for (int q = 0; q < seg_rule.GetNPoints() && hi > lo; q++) {
            const mfem::IntegrationPoint& ip = seg_rule.IntPoint(q);
            const double x = lo + ip.x * (hi - lo);
            const double w = ip.weight * (hi - lo);
            shapes((x - a0) / (a1 - a0), N);
            shapes((x - b0) / (b1 - b0), Nm);
            for (int k = 0; k < 2; k++) {
                for (int l = 0; l < 2; l++) {
                    B[k * MAX_DUAL_NODES + l] += w * N[k] * Nm[l];
                }
            }
        }
        I.coupling.push_back(B);
        I.partner_nodes.push_back(2);
    }
    return I;
}

/**
 * @brief Whether vertex k of an element has no multiplier for component c: it is constrained at a
 *        lower level of the periodic hierarchy, or by an ordinary essential BC (another BC table)
 */
bool NodeDropped(const PeriodicSurface& surface,
                 const SurfaceElement& e,
                 int k,
                 int c,
                 const PeriodicityMask& mask,
                 const std::vector<std::array<bool, 3>>& constrained_elsewhere) {
    const int node = e.nodes[k];
    if (!constrained_elsewhere.empty() && constrained_elsewhere[node][c]) {
        return true;
    }
    return e.on_lower_entity[k] && mask.DropsMultiplier(surface.GetNodeLocation(node), c);
}

/**
 * @brief Constraint rows of one non-mortar element, for every tied component
 *
 * @param tied     tied[c]: this element's face pair or edge group ties component c
 */
void EmitRows(const PeriodicSurface& surface,
              const SurfaceElement& e,
              const std::vector<MortarPartner>& partners,
              const ElementIntegrals& I,
              const std::array<bool, 3>& tied,
              const PeriodicityMask& mask,
              std::vector<Entry>& entries,
              mfem::Vector& row_integrals_l,
              mfem::Vector& row_activity_l,
              const std::function<int(int)>& host_node,
              const std::vector<std::array<bool, 3>>& constrained_elsewhere,
              int element_index,
              bool is_face,
              std::vector<PendingExtension>& pending,
              int& num_extended) {
    const int n = I.num_nodes;
    mfem::DenseMatrix mass(n);
    mfem::Vector lumped(n);
    for (int k = 0; k < n; k++) {
        lumped(k) = I.lumped[k];
        for (int j = 0; j < n; j++) {
            mass(k, j) = I.mass[k * MAX_DUAL_NODES + j];
        }
    }
    const DualCoefficients A0 = ElementDualBasisCoefficients(mass, lumped);
    bool extended = false; // some component needed the extension (counted once per element)

    for (int c = 0; c < 3; c++) {
        if (!tied[c]) {
            continue;
        }
        std::array<bool, MAX_DUAL_NODES> dropped = {false, false, false, false};
        for (int k = 0; k < n; k++) {
            dropped[k] = NodeDropped(surface, e, k, c, mask, constrained_elsewhere);
        }
        const DualCoefficients A = ModifiedDualBasisCoefficients(e.geom, A0, dropped);
        if (std::all_of(dropped.begin(), dropped.begin() + n, [](bool d) {
                return d;
            })) {
            // Every node is constrained at a lower level: extend the multiplier of a kept node of a
            // neighbouring element (the host) onto this element as the constant 1, so the
            // multipliers still sum to 1 here. Its row gets int_E 1 N_j = s_j in the (lower-level)
            // columns of this element and int 1 N^+_l = sum_k B_kl in the mortar columns.
            const int host = host_node(c);
            if (host < 0) {
                // No host on this rank: ask the neighbour ranks (ResolveRemoteHosts)
                PendingExtension pe;
                pe.element = element_index;
                pe.is_face = is_face;
                pe.entity = e.entity;
                pe.component = c;
                pe.nodes.assign(e.nodes.begin(), e.nodes.begin() + n);
                const int nv = mfem::Geometry::NumVerts[e.geom];
                for (int d = 0; d < 3; d++) {
                    pe.centroid[d] = 0.0;
                    for (int k = 0; k < nv; k++) {
                        pe.centroid[d] += surface.GetNodeCoordinate(e.nodes[k], d) / nv;
                    }
                }
                pe.size = 0.0;
                for (int k = 0; k < nv; k++) {
                    double dist = 0.0;
                    for (int d = 0; d < 3; d++) {
                        const double dx = surface.GetNodeCoordinate(e.nodes[k], d) - pe.centroid[d];
                        dist += dx * dx;
                    }
                    pe.size = std::max(pe.size, 2.0 * std::sqrt(dist));
                }
                for (int j = 0; j < n; j++) {
                    pe.row_integral += I.lumped[j];
                    pe.columns.push_back({surface.GetVelocityTrueDof(e.nodes[j], c), -I.lumped[j]});
                }
                for (size_t p = 0; p < partners.size(); p++) {
                    for (int l = 0; l < I.partner_nodes[p]; l++) {
                        double column = 0.0;
                        for (int k = 0; k < n; k++) {
                            column += I.coupling[p][k * MAX_DUAL_NODES + l];
                        }
                        pe.columns.push_back({partners[p].velocity_tdofs[l][c], column});
                    }
                }
                pending.push_back(std::move(pe));
                continue;
            }
            extended = true;
            const int row = surface.GetMultiplierVDof(host, c);
            row_activity_l(row) += 1.0;
            for (int j = 0; j < n; j++) {
                row_integrals_l(row) += I.lumped[j];
                entries.push_back({row, surface.GetVelocityTrueDof(e.nodes[j], c), -I.lumped[j]});
            }
            for (size_t p = 0; p < partners.size(); p++) {
                for (int l = 0; l < I.partner_nodes[p]; l++) {
                    double column = 0.0;
                    for (int k = 0; k < n; k++) {
                        column += I.coupling[p][k * MAX_DUAL_NODES + l];
                    }
                    entries.push_back({row, partners[p].velocity_tdofs[l][c], column});
                }
            }
            continue;
        }
        for (int i = 0; i < n; i++) {
            if (dropped[i]) {
                continue;
            }
            const int row = surface.GetMultiplierVDof(e.nodes[i], c);
            row_activity_l(row) += 1.0;
            // W_i = (A s)_i, D_ij = (A M^E)_ij, A^m_il = (A B)_il
            for (int k = 0; k < n; k++) {
                row_integrals_l(row) += A[i * MAX_DUAL_NODES + k] * I.lumped[k];
            }
            for (int j = 0; j < n; j++) {
                double D_ij = 0.0;
                for (int k = 0; k < n; k++) {
                    D_ij += A[i * MAX_DUAL_NODES + k] * I.mass[k * MAX_DUAL_NODES + j];
                }
                entries.push_back({row, surface.GetVelocityTrueDof(e.nodes[j], c), -D_ij});
            }
            for (size_t p = 0; p < partners.size(); p++) {
                for (int l = 0; l < I.partner_nodes[p]; l++) {
                    double Am_il = 0.0;
                    for (int k = 0; k < n; k++) {
                        Am_il += A[i * MAX_DUAL_NODES + k] * I.coupling[p][k * MAX_DUAL_NODES + l];
                    }
                    entries.push_back({row, partners[p].velocity_tdofs[l][c], Am_il});
                }
            }
        }
    }
    num_extended += extended;
}

/**
 * @brief Host of the multiplier extension for an element whose nodes are all dropped (see EmitRows)
 *
 * Candidates are the kept nodes (for component c) of the elements of the same box entity that share
 * a vertex with the element, on this rank. The candidate closest to the element's centroid is the
 * host (ties: smallest velocity true DOF, so the choice does not depend on element order).
 *
 * @return The host node, or -1 if no neighbouring element of this rank has a kept node
 */
int FindHostNode(const PeriodicSurface& surface,
                 const std::vector<SurfaceElement>& elements,
                 const std::vector<std::vector<int>>& elements_of_node,
                 int element,
                 int c,
                 const PeriodicityMask& mask,
                 const std::vector<std::array<bool, 3>>& constrained_elsewhere) {
    const SurfaceElement& e = elements[element];
    const int n = mfem::Geometry::NumVerts[e.geom];
    double centroid[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < n; k++) {
        for (int d = 0; d < 3; d++) {
            centroid[d] += surface.GetNodeCoordinate(e.nodes[k], d) / n;
        }
    }
    int best = -1;
    double best_dist = 0.0;
    for (int k = 0; k < n; k++) {
        for (int other : elements_of_node[e.nodes[k]]) {
            const SurfaceElement& f = elements[other];
            if (other == element || f.entity != e.entity) {
                continue;
            }
            for (int m = 0; m < mfem::Geometry::NumVerts[f.geom]; m++) {
                const int node = f.nodes[m];
                if (NodeDropped(surface, f, m, c, mask, constrained_elsewhere)) {
                    continue;
                }
                double dist = 0.0;
                for (int d = 0; d < 3; d++) {
                    const double dx = surface.GetNodeCoordinate(node, d) - centroid[d];
                    dist += dx * dx;
                }
                const bool closer = best < 0 || dist < best_dist ||
                                    (dist == best_dist && surface.GetVelocityTrueDof(node, c) <
                                                              surface.GetVelocityTrueDof(best, c));
                if (closer) {
                    best = node;
                    best_dist = dist;
                }
            }
        }
    }
    return best;
}

/// For each surface node, the elements of the list that contain it
std::vector<std::vector<int>> ElementsOfNode(const PeriodicSurface& surface,
                                             const std::vector<SurfaceElement>& elements) {
    std::vector<std::vector<int>> result(surface.GetNumNodes());
    for (int i = 0; i < static_cast<int>(elements.size()); i++) {
        for (int k = 0; k < mfem::Geometry::NumVerts[elements[i].geom]; k++) {
            result[elements[i].nodes[k]].push_back(i);
        }
    }
    return result;
}

/**
 * @brief Hosts on neighbour ranks for the pending extensions (collective)
 *
 * The same rule as FindHostNode, across ranks: the candidates are the kept nodes (component c) of
 * the elements of the same box entity that share a vertex with the pending element. Each pending
 * element asks only the ranks that share one of its nodes (the multiplier space's group
 * topology), sending its centroid and node coordinates. Every rank answers with its best candidate
 * (squared distance to the centroid, then the smallest global velocity true DOF), and the asking
 * rank keeps the best answer, so the choice does not depend on the partition. Nodes are matched by
 * coordinates, to a tolerance relative to the element size.
 *
 * @return For each pending extension, the global multiplier true DOF of its host row, or -1 if no
 *         rank has a candidate
 */
std::vector<HYPRE_BigInt>
ResolveRemoteHosts(PeriodicSurface& surface,
                   const std::vector<SurfaceElement>& faces,
                   const std::vector<SurfaceElement>& segments,
                   const std::vector<std::vector<int>>& faces_of_node,
                   const std::vector<std::vector<int>>& segments_of_node,
                   const PeriodicityMask& mask,
                   const std::vector<std::array<bool, 3>>& constrained_elsewhere,
                   const std::vector<PendingExtension>& pending) {
    mfem::ParFiniteElementSpace& mfes = surface.GetMultiplierSpace();
    MPI_Comm comm = mfes.GetComm();
    int any = pending.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, comm);
    std::vector<HYPRE_BigInt> hosts(pending.size(), -1);
    if (!any) {
        return hosts;
    }

    // Ranks sharing each multiplier L-DOF (group topology of the multiplier space)
    const mfem::GroupCommunicator& gcomm = mfes.GroupComm();
    const mfem::Table& group_ldofs = gcomm.GroupLDofTable();
    const mfem::GroupTopology& gtopo = gcomm.GetGroupTopology();
    std::map<int, std::vector<int>> ranks_of_ldof;
    for (int g = 1; g < group_ldofs.Size(); g++) {
        for (int k = 0; k < group_ldofs.RowSize(g); k++) {
            const int ldof = group_ldofs.GetRow(g)[k];
            for (int m = 0; m < gtopo.GetGroupSize(g); m++) {
                const int rank = gtopo.GetNeighborRank(gtopo.GetGroup(g)[m]);
                if (rank != gtopo.MyRank()) {
                    ranks_of_ldof[ldof].push_back(rank);
                }
            }
        }
    }

    // Requests: id, kind, entity, component, centroid, size, node count, node coordinates
    std::map<int, std::vector<char>> requests;
    for (size_t id = 0; id < pending.size(); id++) {
        const PendingExtension& pe = pending[id];
        std::set<int> destinations;
        for (int node : pe.nodes) {
            const auto it = ranks_of_ldof.find(surface.GetMultiplierVDof(node, 0));
            if (it != ranks_of_ldof.end()) {
                destinations.insert(it->second.begin(), it->second.end());
            }
        }
        for (int rank : destinations) {
            std::vector<char>& m = requests[rank];
            AppendToMessage(m, static_cast<int>(id));
            AppendToMessage(m, static_cast<int>(pe.is_face));
            AppendToMessage(m, pe.entity);
            AppendToMessage(m, pe.component);
            AppendToMessage(m, pe.centroid, 3);
            AppendToMessage(m, pe.size);
            AppendToMessage(m, static_cast<int>(pe.nodes.size()));
            for (int node : pe.nodes) {
                AppendToMessage(m, surface.GetNodeCoordinates(node), 3);
            }
        }
    }
    const auto received = SparseExchange(comm, requests);

    // Answers: id, found, squared distance, tie (global velocity true DOF), host row
    std::map<int, std::vector<char>> answers;
    for (const auto& [rank, message] : received) {
        MessageReader reader(message);
        std::vector<char>& out = answers[rank];
        while (!reader.AtEnd()) {
            const int id = reader.Read<int>();
            const bool is_face = reader.Read<int>() != 0;
            const int entity = reader.Read<int>();
            const int c = reader.Read<int>();
            double centroid[3];
            reader.Read(centroid, 3);
            const double size = reader.Read<double>();
            const int num_nodes = reader.Read<int>();
            std::vector<double> coords(3 * num_nodes);
            reader.Read(coords.data(), coords.size());
            const auto& elements = is_face ? faces : segments;
            const auto& elements_of_node = is_face ? faces_of_node : segments_of_node;
            const double tol = 1.0e-8 * size;
            int best = -1;
            double best_dist = 0.0;
            for (int node = 0; node < surface.GetNumNodes(); node++) {
                bool shared = false;
                for (int k = 0; k < num_nodes && !shared; k++) {
                    shared = true;
                    for (int d = 0; d < 3; d++) {
                        shared = shared && std::abs(surface.GetNodeCoordinate(node, d) -
                                                    coords[3 * k + d]) <= tol;
                    }
                }
                if (!shared) {
                    continue;
                }
                for (int other : elements_of_node[node]) {
                    const SurfaceElement& f = elements[other];
                    if (f.entity != entity) {
                        continue;
                    }
                    for (int m = 0; m < mfem::Geometry::NumVerts[f.geom]; m++) {
                        const int candidate = f.nodes[m];
                        if (NodeDropped(surface, f, m, c, mask, constrained_elsewhere)) {
                            continue;
                        }
                        double dist = 0.0;
                        for (int d = 0; d < 3; d++) {
                            const double dx = surface.GetNodeCoordinate(candidate, d) - centroid[d];
                            dist += dx * dx;
                        }
                        const bool closer = best < 0 || dist < best_dist ||
                                            (dist == best_dist &&
                                             surface.GetVelocityTrueDof(candidate, c) <
                                                 surface.GetVelocityTrueDof(best, c));
                        if (closer) {
                            best = candidate;
                            best_dist = dist;
                        }
                    }
                }
            }
            AppendToMessage(out, id);
            AppendToMessage(out, static_cast<int>(best >= 0));
            AppendToMessage(out, best_dist);
            const HYPRE_BigInt tie = best >= 0 ? surface.GetVelocityTrueDof(best, c) : 0;
            const HYPRE_BigInt row = best >= 0 ? mfes.GetGlobalTDofNumber(
                                                     surface.GetMultiplierVDof(best, c))
                                               : -1;
            AppendToMessage(out, tie);
            AppendToMessage(out, row);
        }
    }
    const auto replies = SparseExchange(comm, answers);
    std::vector<double> best_dist(pending.size(), 0.0);
    std::vector<HYPRE_BigInt> best_tie(pending.size(), 0);
    for (const auto& [rank, message] : replies) {
        MessageReader reader(message);
        while (!reader.AtEnd()) {
            const int id = reader.Read<int>();
            const bool found = reader.Read<int>() != 0;
            const double dist = reader.Read<double>();
            const HYPRE_BigInt tie = reader.Read<HYPRE_BigInt>();
            const HYPRE_BigInt row = reader.Read<HYPRE_BigInt>();
            if (!found) {
                continue;
            }
            if (hosts[id] < 0 || dist < best_dist[id] ||
                (dist == best_dist[id] && tie < best_tie[id])) {
                hosts[id] = row;
                best_dist[id] = dist;
                best_tie[id] = tie;
            }
        }
    }
    return hosts;
}

} // namespace

SurfaceIntegrals IntegrateSurface(const PeriodicSurface& surface, const MortarPairing& pairing) {
    CALI_CXX_MARK_SCOPE("periodic_mortar_integration");
    SurfaceIntegrals integrals;
    const auto& faces = surface.GetFaceElements();
    integrals.faces.resize(faces.size());
    for (size_t i = 0; i < faces.size(); i++) {
        if (faces[i].entity % 2 == 0) { // non-mortar (minimum) face
            integrals.faces[i] = IntegrateFace(surface, faces[i], pairing.face_partners[i]);
        }
    }
    const auto& segments = surface.GetEdgeSegments();
    integrals.edges.resize(segments.size());
    for (size_t i = 0; i < segments.size(); i++) {
        if (segments[i].entity % 4 != 0) { // non-mortar edge (not the reference edge)
            integrals.edges[i] = IntegrateSegment(surface, segments[i], pairing.edge_partners[i]);
        }
    }
    return integrals;
}

AssembledConstraints
AssembleMortarConstraints(PeriodicSurface& surface,
                          const MortarPairing& pairing,
                          const SurfaceIntegrals& integrals,
                          mfem::ParFiniteElementSpace& velocity_fes,
                          const PeriodicityMask& mask,
                          const std::vector<std::array<bool, 3>>& constrained_elsewhere) {
    CALI_CXX_MARK_SCOPE("periodic_mortar_assembly");
    mfem::ParFiniteElementSpace& multiplier_fes = surface.GetMultiplierSpace();
    const int num_rows_l = multiplier_fes.GetVSize();
    mfem::Vector row_integrals_l(num_rows_l), row_activity_l(num_rows_l);
    row_integrals_l = 0.0;
    row_activity_l = 0.0;
    int num_extended = 0, num_without_multiplier = 0;
    std::vector<Entry> entries;
    std::vector<PendingExtension> pending;

    const auto& faces = surface.GetFaceElements();
    const auto& segments = surface.GetEdgeSegments();
    const auto faces_of_node = ElementsOfNode(surface, faces);
    const auto segments_of_node = ElementsOfNode(surface, segments);
    for (size_t i = 0; i < faces.size(); i++) {
        const SurfaceElement& e = faces[i];
        const int axis = e.entity / 2;
        if (e.entity % 2 == 1 ||
            !(mask.face_pair[axis][0] || mask.face_pair[axis][1] || mask.face_pair[axis][2])) {
            continue; // mortar side, or a face pair that ties nothing
        }
        EmitRows(
            surface,
            e,
            pairing.face_partners[i],
            integrals.faces[i],
            mask.face_pair[axis],
            mask,
            entries,
            row_integrals_l,
            row_activity_l,
            [&](int c) {
                return FindHostNode(surface,
                                    faces,
                                    faces_of_node,
                                    static_cast<int>(i),
                                    c,
                                    mask,
                                    constrained_elsewhere);
            },
            constrained_elsewhere,
            static_cast<int>(i),
            true,
            pending,
            num_extended);
    }
    for (size_t i = 0; i < segments.size(); i++) {
        const SurfaceElement& s = segments[i];
        const int axis = s.entity / 4;
        const std::array<bool, 3> tied = {
            mask.EdgeGroupTies(axis, 0), mask.EdgeGroupTies(axis, 1), mask.EdgeGroupTies(axis, 2)};
        if (s.entity % 4 == 0 || !(tied[0] || tied[1] || tied[2])) {
            continue; // reference edge, or an edge group that ties nothing
        }
        EmitRows(
            surface,
            s,
            pairing.edge_partners[i],
            integrals.edges[i],
            tied,
            mask,
            entries,
            row_integrals_l,
            row_activity_l,
            [&](int c) {
                return FindHostNode(surface,
                                    segments,
                                    segments_of_node,
                                    static_cast<int>(i),
                                    c,
                                    mask,
                                    constrained_elsewhere);
            },
            constrained_elsewhere,
            static_cast<int>(i),
            false,
            pending,
            num_extended);
    }

    // Elements whose host lives on a neighbour rank
    std::vector<HYPRE_BigInt> remote_rows = ResolveRemoteHosts(surface,
                                                               faces,
                                                               segments,
                                                               faces_of_node,
                                                               segments_of_node,
                                                               mask,
                                                               constrained_elsewhere,
                                                               pending);

    // Local CSR, rows = multiplier L-DOFs, duplicate (row, col) entries summed
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.row, a.col) < std::tie(b.row, b.col);
    });
    mfem::Array<int> I(num_rows_l + 1);
    std::vector<HYPRE_BigInt> J;
    std::vector<double> values;
    I = 0;
    for (size_t k = 0; k < entries.size(); k++) {
        if (k > 0 && entries[k].row == entries[k - 1].row && entries[k].col == entries[k - 1].col) {
            values.back() += entries[k].value;
            continue;
        }
        J.push_back(entries[k].col);
        values.push_back(entries[k].value);
        I[entries[k].row + 1]++;
    }
    for (int r = 0; r < num_rows_l; r++) {
        I[r + 1] += I[r];
    }

    mfem::HypreParMatrix* P_lambda = multiplier_fes.Dof_TrueDof_Matrix();
    mfem::HypreParMatrix C_local(multiplier_fes.GetComm(),
                                 num_rows_l,
                                 P_lambda->GetGlobalNumRows(),
                                 velocity_fes.GlobalTrueVSize(),
                                 I.GetData(),
                                 J.data(),
                                 values.data(),
                                 P_lambda->GetRowStarts(),
                                 velocity_fes.GetTrueDofOffsets());
    std::unique_ptr<mfem::HypreParMatrix> P_lambda_T(P_lambda->Transpose());

    AssembledConstraints result;
    result.C.reset(mfem::ParMult(P_lambda_T.get(), &C_local, true));
    result.row_integrals.SetSize(multiplier_fes.GetTrueVSize());
    P_lambda->MultTranspose(row_integrals_l, result.row_integrals);
    result.row_activity.SetSize(multiplier_fes.GetTrueVSize());
    P_lambda->MultTranspose(row_activity_l, result.row_activity);

    // Extensions hosted on another rank: their rows go to the host's multiplier true DOF, owned
    // anywhere. Q holds them in local rows k, T^T (k -> host row) moves them, C += T Q; the
    // row integrals and activities follow the same map. Collective only when some rank has one.
    int any_remote = pending.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any_remote, 1, MPI_INT, MPI_MAX, multiplier_fes.GetComm());
    std::set<int> extended_elements, unhosted_elements;
    if (any_remote) {
        MPI_Comm comm = multiplier_fes.GetComm();
        std::vector<int> resolved;
        for (size_t k = 0; k < pending.size(); k++) {
            const int key = 2 * pending[k].element + (pending[k].is_face ? 0 : 1);
            if (remote_rows[k] >= 0) {
                resolved.push_back(static_cast<int>(k));
                extended_elements.insert(key);
            } else {
                unhosted_elements.insert(key);
            }
        }
        const HYPRE_BigInt num_k = static_cast<HYPRE_BigInt>(resolved.size());
        HYPRE_BigInt k_end = 0, k_global = 0;
        MPI_Scan(&num_k, &k_end, 1, HYPRE_MPI_BIG_INT, MPI_SUM, comm);
        MPI_Allreduce(&num_k, &k_global, 1, HYPRE_MPI_BIG_INT, MPI_SUM, comm);
        HYPRE_BigInt k_starts[2] = {k_end - num_k, k_end};
        // T^T: row k has a 1 in the host's global multiplier column
        mfem::Array<int> Ti(static_cast<int>(num_k) + 1), Qi(static_cast<int>(num_k) + 1);
        std::vector<HYPRE_BigInt> Tj, Qj;
        std::vector<double> Tv, Qv;
        mfem::Vector k_integrals(static_cast<int>(num_k)), k_activity(static_cast<int>(num_k));
        Ti[0] = Qi[0] = 0;
        for (int r = 0; r < static_cast<int>(num_k); r++) {
            const PendingExtension& pe = pending[resolved[r]];
            Tj.push_back(remote_rows[resolved[r]]);
            Tv.push_back(1.0);
            Ti[r + 1] = r + 1;
            for (const auto& [col, value] : pe.columns) {
                Qj.push_back(col);
                Qv.push_back(value);
            }
            Qi[r + 1] = static_cast<int>(Qj.size());
            k_integrals(r) = pe.row_integral;
            k_activity(r) = 1.0;
        }
        mfem::HypreParMatrix Tt(comm,
                                static_cast<int>(num_k),
                                k_global,
                                multiplier_fes.GlobalTrueVSize(),
                                Ti.GetData(),
                                Tj.data(),
                                Tv.data(),
                                k_starts,
                                multiplier_fes.GetTrueDofOffsets());
        mfem::HypreParMatrix Q(comm,
                               static_cast<int>(num_k),
                               k_global,
                               velocity_fes.GlobalTrueVSize(),
                               Qi.GetData(),
                               Qj.data(),
                               Qv.data(),
                               k_starts,
                               velocity_fes.GetTrueDofOffsets());
        std::unique_ptr<mfem::HypreParMatrix> T(Tt.Transpose());
        std::unique_ptr<mfem::HypreParMatrix> C_ext(mfem::ParMult(T.get(), &Q, true));
        result.C.reset(mfem::Add(1.0, *result.C, 1.0, *C_ext));
        T->Mult(1.0, k_integrals, 1.0, result.row_integrals);
        T->Mult(1.0, k_activity, 1.0, result.row_activity);
    }
    result.num_extended_elements = num_extended + static_cast<int>(extended_elements.size());
    result.num_elements_without_multiplier = num_without_multiplier +
                                             static_cast<int>(unhosted_elements.size());
    return result;
}

} // namespace exaconstit::periodic
