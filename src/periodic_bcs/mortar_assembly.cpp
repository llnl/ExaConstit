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
#include "periodic_bcs/plane_element_map.hpp"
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

/// Empty integrals of an element with n nodes
ElementIntegrals MakeIntegrals(int n) {
    ElementIntegrals I;
    I.num_nodes = n;
    I.cross.assign(static_cast<size_t>(n) * n, 0.0);
    I.phi_integrals.assign(n, 0.0);
    I.shape_integrals.assign(n, 0.0);
    return I;
}

/**
 * @brief Call f(x, y, w) at the quadrature points of a convex overlap polygon: a fan of triangles
 *        from its first vertex, each with the triangle rule `rule`
 */
template <typename F>
void ForEachOverlapPoint(const std::vector<std::array<double, 2>>& overlap,
                         const mfem::IntegrationRule& rule,
                         F&& f) {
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
        for (int q = 0; q < rule.GetNPoints(); q++) {
            const mfem::IntegrationPoint& tip = rule.IntPoint(q);
            f(q0[0] + tip.x * e1x + tip.y * e2x,
              q0[1] + tip.x * e1y + tip.y * e2y,
              tip.weight * jac);
        }
    }
}

/// Order 1: M^E, s and B of one non-mortar face element (phi = N, so X = M^E and both integral
/// vectors are the lumped mass s)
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
    ElementIntegrals I = MakeIntegrals(nv);
    mfem::Vector N(nv);

    const mfem::IntegrationRule& ir = mfem::IntRules.Get(e.geom, MASS_QUADRATURE_ORDER);
    for (int q = 0; q < ir.GetNPoints(); q++) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        nonmortar.Transformation().SetIntPoint(&ip);
        // |det J|: projected into the face plane an element may be clockwise
        const double w = ip.weight * std::abs(nonmortar.Transformation().Weight());
        nonmortar.Element().CalcShape(ip, N);
        for (int k = 0; k < nv; k++) {
            I.phi_integrals[k] += w * N(k);
            for (int j = 0; j < nv; j++) {
                I.cross[k * nv + j] += w * N(k) * N(j);
            }
        }
    }
    I.shape_integrals = I.phi_integrals;

    const mfem::IntegrationRule& tri_rule = mfem::IntRules.Get(mfem::Geometry::TRIANGLE,
                                                               OVERLAP_QUADRATURE_ORDER);
    for (size_t p = 0; p < partners.size(); p++) {
        const MortarPartner& partner = partners[p];
        const int nvm = mfem::Geometry::NumVerts[partner.geom];
        PlaneElementMap mortar(partner.geom, partner.plane_coords);
        mfem::Vector Nm(nvm);
        std::vector<double> B(static_cast<size_t>(nv) * nvm, 0.0);
        const auto overlap = OverlapPolygon(pts, nv, partner.plane_coords, nvm);
        ForEachOverlapPoint(overlap, tri_rule, [&](double x, double y, double w) {
            nonmortar.Element().CalcShape(nonmortar.ReferencePoint(x, y), N);
            mortar.Element().CalcShape(mortar.ReferencePoint(x, y), Nm);
            for (int k = 0; k < nv; k++) {
                for (int l = 0; l < nvm; l++) {
                    B[k * nvm + l] += w * N(k) * Nm(l);
                }
            }
        });
        I.coupling.push_back(std::move(B));
        I.partner_nodes.push_back(nvm);
        I.partners.push_back(static_cast<int>(p));
    }
    return I;
}

/**
 * @brief Reference point in the order-p parent of a point of one of its linear (LOR) elements
 *
 * The parent's reference coordinates are the (bi)linear interpolation of its reference nodes at
 * the linear element's vertices: exact when the parent's order-p map is the (bi)linear map of its
 * vertices (straight-sided elements, PeriodicSurface::IsMultilinear()).
 *
 * @param N_linear     Linear shape functions of the linear element at the point
 * @param parent_local Position of each vertex of the linear element in the parent's nodes
 * @param parent_fe    The parent's order-p element
 */
mfem::IntegrationPoint ParentPoint(const mfem::Vector& N_linear,
                                   const std::array<int, 4>& parent_local,
                                   const mfem::FiniteElement& parent_fe) {
    double x = 0.0, y = 0.0;
    for (int k = 0; k < N_linear.Size(); k++) {
        const mfem::IntegrationPoint& node = parent_fe.GetNodes().IntPoint(parent_local[k]);
        x += N_linear(k) * node.x;
        y += N_linear(k) * node.y;
    }
    mfem::IntegrationPoint ip;
    ip.Set2(x, y);
    return ip;
}

/**
 * @brief Order p >= 2: X, the phi and shape integrals and B of one non-mortar face parent
 *        (theory manual §9.7)
 *
 * phi_k are the linear shape functions of the parent's refined (LOR) elements, N_j the parent's
 * order-p shape functions, N^+_l those of the mortar partners' order-p elements. X and the
 * integrals are summed over the refined elements; B over the clipped overlaps of each refined
 * element with the refined mortar elements it touches, one block per mortar parent. The order-p
 * shapes are evaluated at the point's parent reference coordinates (ParentPoint()).
 */
ElementIntegrals IntegrateParent(const PeriodicSurface& surface,
                                 const SurfaceParent& parent,
                                 const MortarPairing& pairing) {
    const auto& faces = surface.GetFaceElements();
    const int axis = parent.entity / 2;
    const int order = surface.GetOrder();
    const int n = static_cast<int>(parent.nodes.size());
    const mfem::FiniteElement& parent_fe = surface.GetParentElement(parent.geom);
    ElementIntegrals I = MakeIntegrals(n);
    mfem::Vector N(n);
    // phi_k N_j: degree p + 1 on triangles, p + 1 per direction (and a bilinear Jacobian) on quads
    const int mass_order = std::max(MASS_QUADRATURE_ORDER, 2 * order + 2);
    const int overlap_order = std::max(OVERLAP_QUADRATURE_ORDER, 2 * order + 4);
    const mfem::IntegrationRule& tri_rule = mfem::IntRules.Get(mfem::Geometry::TRIANGLE,
                                                               overlap_order);
    std::map<int, int> block_of_copy; // mortar parent copy -> index in I.coupling

    for (int sub : parent.sub_elements) {
        const SurfaceElement& e = faces[sub];
        const int nv = mfem::Geometry::NumVerts[e.geom];
        std::array<std::array<double, 2>, 4> pts{};
        for (int k = 0; k < nv; k++) {
            pts[k] = PlaneCoordinates(surface.GetNodeCoordinates(e.nodes[k]), false, axis);
        }
        PlaneElementMap nonmortar(e.geom, pts);
        mfem::Vector phi(nv);

        const mfem::IntegrationRule& ir = mfem::IntRules.Get(e.geom, mass_order);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = ir.IntPoint(q);
            nonmortar.Transformation().SetIntPoint(&ip);
            const double w = ip.weight * std::abs(nonmortar.Transformation().Weight());
            nonmortar.Element().CalcShape(ip, phi);
            parent_fe.CalcShape(ParentPoint(phi, e.parent_local, parent_fe), N);
            for (int k = 0; k < nv; k++) {
                const int kk = e.parent_local[k];
                I.phi_integrals[kk] += w * phi(k);
                for (int j = 0; j < n; j++) {
                    I.cross[kk * n + j] += w * phi(k) * N(j);
                }
            }
            for (int j = 0; j < n; j++) {
                I.shape_integrals[j] += w * N(j);
            }
        }

        for (const MortarPartner& partner : pairing.face_partners[sub]) {
            const MortarParentCopy& mortar_parent = pairing.mortar_parents[partner.parent_copy];
            const mfem::FiniteElement& mortar_fe = surface.GetParentElement(mortar_parent.geom);
            const int nm = static_cast<int>(mortar_parent.velocity_tdofs.size());
            const auto [it, inserted] = block_of_copy.insert(
                {partner.parent_copy, static_cast<int>(I.coupling.size())});
            if (inserted) {
                I.coupling.emplace_back(static_cast<size_t>(n) * nm, 0.0);
                I.partner_nodes.push_back(nm);
                I.partners.push_back(partner.parent_copy);
            }
            std::vector<double>& B = I.coupling[it->second];
            const int nvm = mfem::Geometry::NumVerts[partner.geom];
            PlaneElementMap mortar(partner.geom, partner.plane_coords);
            mfem::Vector phi_m(nvm), Nm(nm);
            const auto overlap = OverlapPolygon(pts, nv, partner.plane_coords, nvm);
            ForEachOverlapPoint(overlap, tri_rule, [&](double x, double y, double w) {
                nonmortar.Element().CalcShape(nonmortar.ReferencePoint(x, y), phi);
                mortar.Element().CalcShape(mortar.ReferencePoint(x, y), phi_m);
                mortar_fe.CalcShape(ParentPoint(phi_m, partner.parent_local, mortar_fe), Nm);
                for (int k = 0; k < nv; k++) {
                    const int kk = e.parent_local[k];
                    for (int l = 0; l < nm; l++) {
                        B[kk * nm + l] += w * phi(k) * Nm(l);
                    }
                }
            });
        }
    }
    return I;
}

/// M^E, s and B of one non-mortar box-edge segment (linear at every order)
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
    ElementIntegrals I = MakeIntegrals(2);
    double N[2], Nm[2];

    const mfem::IntegrationRule& ir = mfem::IntRules.Get(mfem::Geometry::SEGMENT,
                                                         MASS_QUADRATURE_ORDER);
    for (int q = 0; q < ir.GetNPoints(); q++) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        shapes(ip.x, N);
        const double w = ip.weight * std::abs(a1 - a0);
        for (int k = 0; k < 2; k++) {
            I.phi_integrals[k] += w * N[k];
            for (int j = 0; j < 2; j++) {
                I.cross[k * 2 + j] += w * N[k] * N[j];
            }
        }
    }
    I.shape_integrals = I.phi_integrals;

    const mfem::IntegrationRule& seg_rule = mfem::IntRules.Get(mfem::Geometry::SEGMENT,
                                                               OVERLAP_QUADRATURE_ORDER);
    for (size_t p = 0; p < partners.size(); p++) {
        const MortarPartner& partner = partners[p];
        const double b0 = partner.plane_coords[0][0];
        const double b1 = partner.plane_coords[1][0];
        const double lo = std::max(std::min(a0, a1), std::min(b0, b1));
        const double hi = std::min(std::max(a0, a1), std::max(b0, b1));
        std::vector<double> B(4, 0.0);
        for (int q = 0; q < seg_rule.GetNPoints() && hi > lo; q++) {
            const mfem::IntegrationPoint& ip = seg_rule.IntPoint(q);
            const double x = lo + ip.x * (hi - lo);
            const double w = ip.weight * (hi - lo);
            shapes((x - a0) / (a1 - a0), N);
            shapes((x - b0) / (b1 - b0), Nm);
            for (int k = 0; k < 2; k++) {
                for (int l = 0; l < 2; l++) {
                    B[k * 2 + l] += w * N[k] * Nm[l];
                }
            }
        }
        I.coupling.push_back(std::move(B));
        I.partner_nodes.push_back(2);
        I.partners.push_back(static_cast<int>(p));
    }
    return I;
}

/**
 * @brief A non-mortar element as the row assembly sees it: a face parent or a box-edge segment
 */
struct RowElement {
    mfem::Geometry::Type geom = mfem::Geometry::INVALID;
    int entity = -1;
    /// Surface nodes; the first NumVerts[geom] are the vertices
    std::vector<int> nodes;
    /// on_lower_entity[k]: node k lies on a lower level of the box hierarchy
    std::vector<bool> on_lower_entity;
    /// Element edges as pairs of local nodes (the refined elements' edges at order p >= 2)
    std::vector<std::array<int, 2>> edges;
    /// unity[k]: node k's multiplier belongs to the partition of unity (PeriodicSurface::
    /// IsUnityNode())
    std::vector<bool> unity;
};

/// The row elements of the face parents (one per parent, same order)
std::vector<RowElement> FaceRowElements(const PeriodicSurface& surface) {
    const auto& faces = surface.GetFaceElements();
    std::vector<RowElement> result;
    result.reserve(surface.GetFaceParents().size());
    for (const SurfaceParent& parent : surface.GetFaceParents()) {
        RowElement r;
        r.geom = parent.geom;
        r.entity = parent.entity;
        r.nodes = parent.nodes;
        r.on_lower_entity = parent.on_lower_entity;
        r.unity.resize(parent.nodes.size());
        for (size_t k = 0; k < parent.nodes.size(); k++) {
            r.unity[k] = surface.IsUnityNode(parent.geom, static_cast<int>(k));
        }
        std::set<std::array<int, 2>> edges;
        for (int sub : parent.sub_elements) {
            const SurfaceElement& e = faces[sub];
            for (const auto& edge : LinearElementEdges(e.geom)) {
                const int a = e.parent_local[edge[0]], b = e.parent_local[edge[1]];
                edges.insert({std::min(a, b), std::max(a, b)});
            }
        }
        r.edges.assign(edges.begin(), edges.end());
        result.push_back(std::move(r));
    }
    return result;
}

/// The row elements of the box-edge segments (one per segment, same order)
std::vector<RowElement> SegmentRowElements(const PeriodicSurface& surface) {
    std::vector<RowElement> result;
    for (const SurfaceElement& s : surface.GetEdgeSegments()) {
        RowElement r;
        r.geom = s.geom;
        r.entity = s.entity;
        r.nodes = {s.nodes[0], s.nodes[1]};
        r.on_lower_entity = {s.on_lower_entity[0], s.on_lower_entity[1]};
        r.edges = LinearElementEdges(mfem::Geometry::SEGMENT);
        r.unity = {true, true};
        result.push_back(std::move(r));
    }
    return result;
}

/**
 * @brief Whether node k of an element has no multiplier for component c: it is constrained at a
 *        lower level of the periodic hierarchy, or by an ordinary essential BC (another BC table)
 */
bool NodeDropped(const PeriodicSurface& surface,
                 const RowElement& e,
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
                                             const std::vector<RowElement>& elements) {
    std::vector<std::vector<int>> result(surface.GetNumNodes());
    for (int i = 0; i < static_cast<int>(elements.size()); i++) {
        for (int node : elements[i].nodes) {
            result[node].push_back(i);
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
 * @brief Score the kept unity nodes (component c) of the elements of box entity `entity` that
 *        contain one of `nodes`, against a centroid; keeps the best in `best`
 *
 * The one rule for the extension's host, used by this rank for its own elements and to answer
 * the neighbour ranks (ResolveHosts()). Only nodes of the partition of unity can host: the
 * extension is their multiplier continued as the constant 1.
 */
void ScoreHostCandidates(const EmitContext& ctx,
                         const std::vector<RowElement>& elements,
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
            const RowElement& f = elements[other];
            if (other == exclude_element || f.entity != entity) {
                continue;
            }
            for (int m = 0; m < static_cast<int>(f.nodes.size()); m++) {
                if (!f.unity[m] ||
                    NodeDropped(ctx.surface, f, m, c, ctx.mask, ctx.constrained_elsewhere)) {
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
 * The multipliers are \f$\tilde M = \tilde A \phi\f$ with \f$A = \mathrm{diag}(d) X^{-1}\f$ and
 * \f$d_j = \int_E N_j\f$ on the unity nodes, \f$\int_E \phi_j\f$ on the others (theory manual
 * §9.7), after the crosspoint modification for the component at hand.
 *
 * @param partner_tdofs    Per mortar partner block of I: the velocity true DOFs of its nodes
 * @param tied             tied[c]: this element's face pair or edge group ties component c
 * @param elements         The face or edge row elements the element belongs to
 * @param elements_of_node ElementsOfNode() of that list
 */
void EmitRows(EmitContext& ctx,
              const RowElement& e,
              const std::vector<const std::array<HYPRE_BigInt, 3>*>& partner_tdofs,
              const ElementIntegrals& I,
              const std::array<bool, 3>& tied,
              const std::vector<RowElement>& elements,
              const std::vector<std::vector<int>>& elements_of_node,
              int element_index,
              bool is_face) {
    const PeriodicSurface& surface = ctx.surface;
    const int n = I.num_nodes;
    mfem::DenseMatrix cross(n);
    mfem::Vector scale(n);
    for (int k = 0; k < n; k++) {
        scale(k) = e.unity[k] ? I.shape_integrals[k] : I.phi_integrals[k];
        for (int j = 0; j < n; j++) {
            cross(k, j) = I.cross[k * n + j];
        }
    }
    const std::vector<double> A0 = BiorthogonalCoefficients(cross, scale);
    const int key = 2 * element_index + (is_face ? 0 : 1);

    for (int c = 0; c < 3; c++) {
        if (!tied[c]) {
            continue;
        }
        std::vector<bool> dropped(n, false);
        bool any_kept_unity = false;
        for (int k = 0; k < n; k++) {
            dropped[k] = NodeDropped(surface, e, k, c, ctx.mask, ctx.constrained_elsewhere);
            any_kept_unity = any_kept_unity || (!dropped[k] && e.unity[k]);
        }
        const std::vector<double> A = ModifiedCoefficients(n, e.edges, A0, dropped, e.unity);
        if (!any_kept_unity) {
            // No kept node of the partition of unity (at order 1: every node is constrained at a
            // lower level): extend the multiplier of a kept unity node of a neighbouring element
            // (the host) onto this element as the constant 1, so the multipliers still sum to 1
            // here. Its row gets int_E 1 N_j in the element's own columns and int 1 N^+_l =
            // sum_k B_kl (the phi sum to 1) in the mortar columns.
            PendingExtension pe;
            pe.element = element_index;
            pe.is_face = is_face;
            pe.entity = e.entity;
            pe.component = c;
            const int nv = mfem::Geometry::NumVerts[e.geom];
            pe.vertices = e.nodes;
            for (int d = 0; d < 3; d++) {
                pe.centroid[d] = 0.0;
                for (int k = 0; k < nv; k++) {
                    pe.centroid[d] += surface.GetNodeCoordinate(e.nodes[k], d) / nv;
                }
            }
            for (int j = 0; j < n; j++) {
                pe.row_integral += I.shape_integrals[j];
                pe.columns.push_back(
                    {surface.GetVelocityTrueDof(e.nodes[j], c), -I.shape_integrals[j]});
            }
            for (size_t p = 0; p < I.coupling.size(); p++) {
                for (int l = 0; l < I.partner_nodes[p]; l++) {
                    double column = 0.0;
                    for (int k = 0; k < n; k++) {
                        column += I.coupling[p][k * I.partner_nodes[p] + l];
                    }
                    pe.columns.push_back({partner_tdofs[p][l][c], column});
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
            } else {
                ctx.extended.insert(key);
                const int row = surface.GetMultiplierVDof(pe.best.node, c);
                ctx.row_activity_l(row) += 1.0;
                ctx.row_integrals_l(row) += pe.row_integral;
                for (const auto& [col, value] : pe.columns) {
                    ctx.entries.push_back({row, col, value});
                }
            }
        }
        for (int i = 0; i < n; i++) {
            if (dropped[i]) {
                continue;
            }
            const int row = surface.GetMultiplierVDof(e.nodes[i], c);
            ctx.row_activity_l(row) += 1.0;
            // W_i = (A s_phi)_i, D_ij = (A X)_ij, A^m_il = (A B)_il
            for (int k = 0; k < n; k++) {
                ctx.row_integrals_l(row) += A[i * n + k] * I.phi_integrals[k];
            }
            for (int j = 0; j < n; j++) {
                double D_ij = 0.0;
                for (int k = 0; k < n; k++) {
                    D_ij += A[i * n + k] * I.cross[k * n + j];
                }
                ctx.entries.push_back({row, surface.GetVelocityTrueDof(e.nodes[j], c), -D_ij});
            }
            for (size_t p = 0; p < I.coupling.size(); p++) {
                const int nm = I.partner_nodes[p];
                for (int l = 0; l < nm; l++) {
                    double Am_il = 0.0;
                    for (int k = 0; k < n; k++) {
                        Am_il += A[i * n + k] * I.coupling[p][k * nm + l];
                    }
                    ctx.entries.push_back({row, partner_tdofs[p][l][c], Am_il});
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
                  const std::vector<RowElement>& faces,
                  const std::vector<RowElement>& segments,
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
    const auto& parents = surface.GetFaceParents();
    integrals.faces.resize(parents.size());
    for (size_t i = 0; i < parents.size(); i++) {
        if (parents[i].entity % 2 != 0) {
            continue; // mortar (maximum) face
        }
        if (surface.GetOrder() == 1) {
            // The parent is the linear face element i itself
            integrals.faces[i] = IntegrateFace(
                surface, surface.GetFaceElements()[i], pairing.face_partners[i]);
        } else {
            integrals.faces[i] = IntegrateParent(surface, parents[i], pairing);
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

    const std::vector<RowElement> faces = FaceRowElements(surface);
    const std::vector<RowElement> segments = SegmentRowElements(surface);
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
    std::vector<const std::array<HYPRE_BigInt, 3>*> partner_tdofs;
    for (size_t i = 0; i < faces.size(); i++) {
        const RowElement& e = faces[i];
        const int axis = e.entity / 2;
        if (e.entity % 2 == 1 ||
            !(mask.face_pair[axis][0] || mask.face_pair[axis][1] || mask.face_pair[axis][2])) {
            continue; // mortar side, or a face pair that ties nothing
        }
        partner_tdofs.clear();
        for (int p : integrals.faces[i].partners) {
            partner_tdofs.push_back(surface.GetOrder() == 1
                                        ? pairing.face_partners[i][p].velocity_tdofs.data()
                                        : pairing.mortar_parents[p].velocity_tdofs.data());
        }
        EmitRows(ctx,
                 e,
                 partner_tdofs,
                 integrals.faces[i],
                 mask.face_pair[axis],
                 faces,
                 faces_of_node,
                 static_cast<int>(i),
                 true);
    }
    for (size_t i = 0; i < segments.size(); i++) {
        const RowElement& s = segments[i];
        const int axis = s.entity / 4;
        const std::array<bool, 3> tied = {
            mask.EdgeGroupTies(axis, 0), mask.EdgeGroupTies(axis, 1), mask.EdgeGroupTies(axis, 2)};
        if (s.entity % 4 == 0 || !(tied[0] || tied[1] || tied[2])) {
            continue; // reference edge, or an edge group that ties nothing
        }
        partner_tdofs.clear();
        for (int p : integrals.edges[i].partners) {
            partner_tdofs.push_back(pairing.edge_partners[i][p].velocity_tdofs.data());
        }
        EmitRows(ctx,
                 s,
                 partner_tdofs,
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
