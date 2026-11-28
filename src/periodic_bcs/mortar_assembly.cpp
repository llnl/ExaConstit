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
 * @brief A candidate host of the multiplier extension (see EmitRows), compared the same way on
 *        every rank
 *
 * The best candidate is the kept node closest to the element's centroid; exact distance ties go
 * to the smallest reference coordinates (x, then y, then z). Both keys are computed from the same
 * doubles on every rank, so the choice does not depend on the partition or on any DOF numbering.
 */
struct HostCandidate {
    bool found = false;
    double distance2 = 0.0;         ///< Squared distance to the element's centroid
    std::array<double, 3> key = {}; ///< Reference coordinates of the node (tie-break)
    int node = -1;                  ///< Surface node (on the rank that found it)
    HYPRE_BigInt row = -1;          ///< Global multiplier true DOF of the node's component-c row

    bool BetterThan(const HostCandidate& other) const {
        return found && (!other.found || distance2 < other.distance2 ||
                         (distance2 == other.distance2 && key < other.key));
    }
};

/**
 * @brief An all-dropped element (component c) whose host is chosen across ranks (see EmitRows)
 *
 * Every all-dropped element with a vertex shared with another rank is resolved this way, because a
 * closer candidate may live there; the local candidate is the starting point. Its row entries are
 * kept until ResolveHosts() has chosen the host; they then go to the host's multiplier row on
 * whichever rank owns it.
 */
struct PendingExtension {
    int element;               ///< Index in the face or edge-segment list
    bool is_face;              ///< Face element (true) or box-edge segment (false)
    int entity;                ///< Box face or edge of the element
    int component;             ///< Velocity component c
    double centroid[3];        ///< Centroid of the element's vertices
    std::vector<int> vertices; ///< Vertex surface nodes (3 or 4 for a face, 2 for a segment)
    HostCandidate best;        ///< Best candidate so far (this rank's, then the merged one)
    double row_integral = 0.0; ///< int_E 1 (the element's lumped masses summed)
    /// The extension row: the element's own (lower-level) columns, then the summed mortar columns
    /// (element nodes + sum of the partners' nodes entries)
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

/// What every EmitRows() call shares: the inputs that do not change per element, and the outputs
struct EmitContext {
    const PeriodicSurface& surface;
    const PeriodicityMask& mask;
    /// constrained_elsewhere[node][c]: node fixed in component c by another BC table (may be empty)
    const std::vector<std::array<bool, 3>>& constrained_elsewhere;
    /// shared_node[node]: the node is shared with another rank (its host may be found there)
    const std::vector<bool>& shared_node;
    std::vector<Entry>& entries;
    mfem::Vector& row_integrals_l;
    mfem::Vector& row_activity_l;
    std::vector<PendingExtension>& pending;
    /// Elements extended with a host on this rank (keys 2 element + (face ? 0 : 1))
    std::set<int>& extended;
};

/**
 * @brief Score the kept nodes (component c) of the elements of box entity `entity` that contain one
 *        of `nodes`, against a centroid; keeps the best in `best`
 *
 * The one rule for the extension's host, used by this rank for its own elements and to answer
 * the neighbour ranks (ResolveHosts()).
 */
void ScoreHostCandidates(const EmitContext& ctx,
                         const std::vector<SurfaceElement>& elements,
                         const std::vector<std::vector<int>>& elements_of_node,
                         const std::vector<int>& nodes,
                         int exclude_element,
                         int entity,
                         int c,
                         const double centroid[3],
                         HostCandidate& best) {
    mfem::ParFiniteElementSpace& mfes =
        const_cast<PeriodicSurface&>(ctx.surface).GetMultiplierSpace();
    for (int node : nodes) {
        for (int other : elements_of_node[node]) {
            const SurfaceElement& f = elements[other];
            if (other == exclude_element || f.entity != entity) {
                continue;
            }
            for (int m = 0; m < mfem::Geometry::NumVerts[f.geom]; m++) {
                if (NodeDropped(ctx.surface, f, m, c, ctx.mask, ctx.constrained_elsewhere)) {
                    continue;
                }
                HostCandidate candidate;
                candidate.found = true;
                candidate.node = f.nodes[m];
                for (int d = 0; d < 3; d++) {
                    candidate.key[d] = ctx.surface.GetNodeCoordinate(candidate.node, d);
                    const double dx = candidate.key[d] - centroid[d];
                    candidate.distance2 += dx * dx;
                }
                if (candidate.BetterThan(best)) {
                    candidate.row = mfes.GetGlobalTDofNumber(
                        ctx.surface.GetMultiplierVDof(candidate.node, c));
                    best = candidate;
                }
            }
        }
    }
}

/**
 * @brief Constraint rows of one non-mortar element, for every tied component
 *
 * @param tied             tied[c]: this element's face pair or edge group ties component c
 * @param elements         The face or edge-segment list the element belongs to
 * @param elements_of_node ElementsOfNode() of that list
 */
void EmitRows(EmitContext& ctx,
              const SurfaceElement& e,
              const std::vector<MortarPartner>& partners,
              const ElementIntegrals& I,
              const std::array<bool, 3>& tied,
              const std::vector<SurfaceElement>& elements,
              const std::vector<std::vector<int>>& elements_of_node,
              int element_index,
              bool is_face) {
    const PeriodicSurface& surface = ctx.surface;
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
    const int key = 2 * element_index + (is_face ? 0 : 1);

    for (int c = 0; c < 3; c++) {
        if (!tied[c]) {
            continue;
        }
        std::array<bool, MAX_DUAL_NODES> dropped = {false, false, false, false};
        for (int k = 0; k < n; k++) {
            dropped[k] = NodeDropped(surface, e, k, c, ctx.mask, ctx.constrained_elsewhere);
        }
        const DualCoefficients A = ModifiedDualBasisCoefficients(e.geom, A0, dropped);
        if (std::all_of(dropped.begin(), dropped.begin() + n, [](bool d) {
                return d;
            })) {
            // Every node is constrained at a lower level: extend the multiplier of a kept node of a
            // neighbouring element (the host) onto this element as the constant 1, so the
            // multipliers still sum to 1 here. Its row gets int_E 1 N_j = s_j in the (lower-level)
            // columns of this element and int 1 N^+_l = sum_k B_kl in the mortar columns.
            PendingExtension pe;
            pe.element = element_index;
            pe.is_face = is_face;
            pe.entity = e.entity;
            pe.component = c;
            const int nv = mfem::Geometry::NumVerts[e.geom];
            pe.vertices.assign(e.nodes.begin(), e.nodes.begin() + nv);
            for (int d = 0; d < 3; d++) {
                pe.centroid[d] = 0.0;
                for (int k = 0; k < nv; k++) {
                    pe.centroid[d] += surface.GetNodeCoordinate(e.nodes[k], d) / nv;
                }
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
            ScoreHostCandidates(ctx,
                                elements,
                                elements_of_node,
                                pe.vertices,
                                element_index,
                                e.entity,
                                c,
                                pe.centroid,
                                pe.best);
            const bool shared = std::any_of(pe.vertices.begin(), pe.vertices.end(), [&](int v) {
                return ctx.shared_node[v];
            });
            if (shared || !pe.best.found) {
                // A closer candidate may be on a rank sharing a vertex (ResolveHosts)
                ctx.pending.push_back(std::move(pe));
                continue;
            }
            ctx.extended.insert(key);
            const int row = surface.GetMultiplierVDof(pe.best.node, c);
            ctx.row_activity_l(row) += 1.0;
            ctx.row_integrals_l(row) += pe.row_integral;
            for (const auto& [col, value] : pe.columns) {
                ctx.entries.push_back({row, col, value});
            }
            continue;
        }
        for (int i = 0; i < n; i++) {
            if (dropped[i]) {
                continue;
            }
            const int row = surface.GetMultiplierVDof(e.nodes[i], c);
            ctx.row_activity_l(row) += 1.0;
            // W_i = (A s)_i, D_ij = (A M^E)_ij, A^m_il = (A B)_il
            for (int k = 0; k < n; k++) {
                ctx.row_integrals_l(row) += A[i * MAX_DUAL_NODES + k] * I.lumped[k];
            }
            for (int j = 0; j < n; j++) {
                double D_ij = 0.0;
                for (int k = 0; k < n; k++) {
                    D_ij += A[i * MAX_DUAL_NODES + k] * I.mass[k * MAX_DUAL_NODES + j];
                }
                ctx.entries.push_back({row, surface.GetVelocityTrueDof(e.nodes[j], c), -D_ij});
            }
            for (size_t p = 0; p < partners.size(); p++) {
                for (int l = 0; l < I.partner_nodes[p]; l++) {
                    double Am_il = 0.0;
                    for (int k = 0; k < n; k++) {
                        Am_il += A[i * MAX_DUAL_NODES + k] * I.coupling[p][k * MAX_DUAL_NODES + l];
                    }
                    ctx.entries.push_back({row, partners[p].velocity_tdofs[l][c], Am_il});
                }
            }
        }
    }
}

/**
 * @brief Ranks that share each multiplier L-DOF (local "L-DOF" = this rank's copy of a node's DOF)
 *
 * From the multiplier space's group topology: a group is a set of ranks that hold the same nodes.
 * Only local information, no communication.
 */
std::map<int, std::vector<int>> RanksOfSharedLDofs(mfem::ParFiniteElementSpace& mfes) {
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
    return ranks_of_ldof;
}

/**
 * @brief Choose the hosts of the pending extensions across ranks (collective)
 *
 * Each pending element asks the ranks that share one of its vertices, sending its centroid and
 * the global multiplier true DOFs (component 0) of its shared vertices, an exact key for the
 * node on every rank. Each rank answers with its best candidate under the same rule
 * (ScoreHostCandidates() from its copies of those vertices), and the asking rank keeps the best of
 * its own candidate and the answers. The pending list is updated in place (PendingExtension::best).
 *
 * @return Whether any rank had a pending extension (the caller's collective branch)
 */
bool ResolveHosts(const EmitContext& ctx,
                  const std::vector<SurfaceElement>& faces,
                  const std::vector<SurfaceElement>& segments,
                  const std::vector<std::vector<int>>& faces_of_node,
                  const std::vector<std::vector<int>>& segments_of_node,
                  const std::map<int, std::vector<int>>& ranks_of_ldof,
                  std::vector<PendingExtension>& pending) {
    PeriodicSurface& surface = const_cast<PeriodicSurface&>(ctx.surface);
    mfem::ParFiniteElementSpace& mfes = surface.GetMultiplierSpace();
    MPI_Comm comm = mfes.GetComm();
    int any = pending.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, comm);
    if (!any) {
        return false;
    }
    auto node_key = [&](int node) {
        return mfes.GetGlobalTDofNumber(surface.GetMultiplierVDof(node, 0));
    };

    // Requests: id, kind, entity, component, centroid, number of shared vertices, their keys
    std::map<int, std::vector<char>> requests;
    for (size_t id = 0; id < pending.size(); id++) {
        const PendingExtension& pe = pending[id];
        std::set<int> destinations;
        std::vector<HYPRE_BigInt> shared_keys;
        for (int node : pe.vertices) {
            const auto it = ranks_of_ldof.find(surface.GetMultiplierVDof(node, 0));
            if (it != ranks_of_ldof.end()) {
                destinations.insert(it->second.begin(), it->second.end());
                shared_keys.push_back(node_key(node));
            }
        }
        for (int rank : destinations) {
            std::vector<char>& m = requests[rank];
            AppendToMessage(m, static_cast<int>(id));
            AppendToMessage(m, static_cast<int>(pe.is_face));
            AppendToMessage(m, pe.entity);
            AppendToMessage(m, pe.component);
            AppendToMessage(m, pe.centroid, 3);
            AppendToMessage(m, static_cast<int>(shared_keys.size()));
            for (HYPRE_BigInt k : shared_keys) {
                AppendToMessage(m, k);
            }
        }
    }
    const auto received = SparseExchange(comm, requests);

    // This rank's shared nodes by key (built once per call)
    std::map<HYPRE_BigInt, int> node_of_key;
    if (!received.empty()) {
        for (int node = 0; node < surface.GetNumNodes(); node++) {
            if (ctx.shared_node[node]) {
                node_of_key[node_key(node)] = node;
            }
        }
    }

    // Answers: id, found, squared distance, key, host row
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
            const int num_keys = reader.Read<int>();
            std::vector<int> nodes;
            for (int k = 0; k < num_keys; k++) {
                const auto it = node_of_key.find(reader.Read<HYPRE_BigInt>());
                if (it != node_of_key.end()) {
                    nodes.push_back(it->second);
                }
            }
            HostCandidate best;
            ScoreHostCandidates(ctx,
                                is_face ? faces : segments,
                                is_face ? faces_of_node : segments_of_node,
                                nodes,
                                -1, // the asking element lives on the asking rank only
                                entity,
                                c,
                                centroid,
                                best);
            AppendToMessage(out, id);
            AppendToMessage(out, static_cast<int>(best.found));
            AppendToMessage(out, best.distance2);
            AppendToMessage(out, best.key.data(), 3);
            AppendToMessage(out, best.row);
        }
    }
    const auto replies = SparseExchange(comm, answers);
    for (const auto& [rank, message] : replies) {
        MessageReader reader(message);
        while (!reader.AtEnd()) {
            HostCandidate answer;
            const int id = reader.Read<int>();
            answer.found = reader.Read<int>() != 0;
            answer.distance2 = reader.Read<double>();
            reader.Read(answer.key.data(), 3);
            answer.row = reader.Read<HYPRE_BigInt>();
            if (answer.BetterThan(pending[id].best)) {
                pending[id].best = answer;
            }
        }
    }
    return true;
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
    std::vector<Entry> entries;
    std::vector<PendingExtension> pending;
    std::set<int> extended;

    const auto& faces = surface.GetFaceElements();
    const auto& segments = surface.GetEdgeSegments();
    const auto faces_of_node = ElementsOfNode(surface, faces);
    const auto segments_of_node = ElementsOfNode(surface, segments);
    const auto ranks_of_ldof = RanksOfSharedLDofs(multiplier_fes);
    std::vector<bool> shared_node(surface.GetNumNodes(), false);
    for (int node = 0; node < surface.GetNumNodes(); node++) {
        shared_node[node] = ranks_of_ldof.count(surface.GetMultiplierVDof(node, 0)) > 0;
    }
    EmitContext ctx{surface,
                    mask,
                    constrained_elsewhere,
                    shared_node,
                    entries,
                    row_integrals_l,
                    row_activity_l,
                    pending,
                    extended};
    for (size_t i = 0; i < faces.size(); i++) {
        const SurfaceElement& e = faces[i];
        const int axis = e.entity / 2;
        if (e.entity % 2 == 1 ||
            !(mask.face_pair[axis][0] || mask.face_pair[axis][1] || mask.face_pair[axis][2])) {
            continue; // mortar side, or a face pair that ties nothing
        }
        EmitRows(ctx,
                 e,
                 pairing.face_partners[i],
                 integrals.faces[i],
                 mask.face_pair[axis],
                 faces,
                 faces_of_node,
                 static_cast<int>(i),
                 true);
    }
    for (size_t i = 0; i < segments.size(); i++) {
        const SurfaceElement& s = segments[i];
        const int axis = s.entity / 4;
        const std::array<bool, 3> tied = {
            mask.EdgeGroupTies(axis, 0), mask.EdgeGroupTies(axis, 1), mask.EdgeGroupTies(axis, 2)};
        if (s.entity % 4 == 0 || !(tied[0] || tied[1] || tied[2])) {
            continue; // reference edge, or an edge group that ties nothing
        }
        EmitRows(ctx,
                 s,
                 pairing.edge_partners[i],
                 integrals.edges[i],
                 tied,
                 segments,
                 segments_of_node,
                 static_cast<int>(i),
                 false);
    }

    // Extensions whose host may be on another rank
    const bool any_pending = ResolveHosts(
        ctx, faces, segments, faces_of_node, segments_of_node, ranks_of_ldof, pending);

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

    // Pending extensions: their rows go to the host's multiplier true DOF, owned by any rank. This
    // rank cannot write into a row another rank owns, so it builds a matrix Q with one row k per
    // resolved extension (k numbered across ranks), T^T (k -> host row) moves those rows to their
    // owners through hypre's product, and C += T Q. Q may hold a column twice in a row (one mortar
    // node in two partners); the product sums them. The row integrals and activities follow T.
    std::set<int> unhosted;
    if (any_pending) {
        MPI_Comm comm = multiplier_fes.GetComm();
        std::vector<int> resolved;
        for (size_t k = 0; k < pending.size(); k++) {
            const int key = 2 * pending[k].element + (pending[k].is_face ? 0 : 1);
            if (pending[k].best.found) {
                resolved.push_back(static_cast<int>(k));
                extended.insert(key);
            } else {
                unhosted.insert(key);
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
            Tj.push_back(pe.best.row);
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
    // Per element, once (an element may be extended in several components)
    result.num_extended_elements = static_cast<int>(extended.size());
    result.num_elements_without_multiplier = static_cast<int>(unhosted.size());
    return result;
}

} // namespace exaconstit::periodic
