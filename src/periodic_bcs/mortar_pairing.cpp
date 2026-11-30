#include "periodic_bcs/mortar_pairing.hpp"

#include "utilities/mechanics_log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>

#include "periodic_bcs/plane_polygon.hpp"
#include "periodic_bcs/sparse_exchange.hpp"

namespace exaconstit::periodic {

namespace {

/// 3 face pairs, then for each axis its 3 non-mortar edges against the reference edge
constexpr int NUM_PROBLEMS = 12;
constexpr int NONMORTAR = 0;
constexpr int MORTAR = 1;
/// Pairs whose overlap is below this fraction of the non-mortar element are round-off, not
/// contact. Well below the 1e-13 accuracy the constraint checks require.
constexpr double MIN_RELATIVE_OVERLAP = 1.0e-14;

/// The two sides of one pairing problem
struct Problem {
    bool is_edge;
    int axis;             ///< face normal axis, or the axis the edges run along
    int nonmortar_entity; ///< box face or edge carrying the multipliers
    int mortar_entity;    ///< box face or edge it is tied to
};

/// The 12 problems, built from PeriodicBox's numbering: the face pairs (minimum face against
/// maximum face), then for every edge direction its three non-mortar edges against the reference
/// edge at the minimum of both transverse axes
const std::array<Problem, NUM_PROBLEMS>& Problems() {
    static const std::array<Problem, NUM_PROBLEMS> problems = [] {
        std::array<Problem, NUM_PROBLEMS> list{};
        int p = 0;
        for (int axis = 0; axis < 3; axis++) {
            list[p++] = {
                false, axis, PeriodicBox::FaceIndex(axis, 0), PeriodicBox::FaceIndex(axis, 1)};
        }
        for (int axis = 0; axis < 3; axis++) {
            for (const auto& [side_b, side_c] :
                 {std::pair{1, 0}, std::pair{0, 1}, std::pair{1, 1}}) {
                list[p++] = {true,
                             axis,
                             PeriodicBox::EdgeIndex(axis, side_b, side_c),
                             PeriodicBox::EdgeIndex(axis, 0, 0)};
            }
        }
        return list;
    }();
    return problems;
}

/// (problem, role) pairs an entity takes part in (a reference edge is the mortar side of three)
std::vector<std::array<int, 2>> ProblemsOf(bool is_edge, int entity) {
    std::vector<std::array<int, 2>> result;
    for (int p = 0; p < NUM_PROBLEMS; p++) {
        const Problem& prob = Problems()[p];
        if (prob.is_edge != is_edge) {
            continue;
        }
        if (prob.nonmortar_entity == entity) {
            result.push_back({p, NONMORTAR});
        } else if (prob.mortar_entity == entity) {
            result.push_back({p, MORTAR});
        }
    }
    return result;
}

/// One surface element sent to a tile owner
struct ElementCopy {
    int problem;
    int role;
    int origin_rank;
    int origin_index;
    int tile;
    int num_vertices;
    MortarPartner data;
};

/// Bounding box in plane coordinates
struct PlaneBox {
    std::array<double, 2> lo;
    std::array<double, 2> hi;
};

PlaneBox BoundingBox(const MortarPartner& e, int num_vertices) {
    PlaneBox b{{e.plane_coords[0][0], e.plane_coords[0][1]},
               {e.plane_coords[0][0], e.plane_coords[0][1]}};
    for (int k = 1; k < num_vertices; k++) {
        for (int d = 0; d < 2; d++) {
            b.lo[d] = std::min(b.lo[d], e.plane_coords[k][d]);
            b.hi[d] = std::max(b.hi[d], e.plane_coords[k][d]);
        }
    }
    return b;
}

/// Uniform tile grid over the plane of one problem
struct TileGrid {
    std::array<double, 2> lo;
    std::array<double, 2> hi;
    std::array<int, 2> num;
    long long offset; ///< global number of this problem's first tile

    int TileIndex(int d, double x) const {
        if (num[d] == 1) {
            return 0;
        }
        const double h = (hi[d] - lo[d]) / num[d];
        const int i = static_cast<int>(std::floor((x - lo[d]) / h));
        return std::clamp(i, 0, num[d] - 1);
    }
};

/// Rank owning a global tile number: a fixed integer hash, so the result does not depend on the
/// platform, spreads neighbouring tiles over ranks
int TileOwner(long long tile, int num_ranks) {
    uint64_t z = static_cast<uint64_t>(tile) + 0x9e3779b97f4a7c15ULL; // splitmix64 finalizer
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<int>(z % static_cast<uint64_t>(num_ranks));
}

/// Length or area overlap of a non-mortar and a mortar element, relative to the non-mortar size
double RelativeOverlap(const ElementCopy& n, const ElementCopy& m, bool is_edge) {
    if (is_edge) {
        const double a0 = std::min(n.data.plane_coords[0][0], n.data.plane_coords[1][0]);
        const double a1 = std::max(n.data.plane_coords[0][0], n.data.plane_coords[1][0]);
        const double b0 = std::min(m.data.plane_coords[0][0], m.data.plane_coords[1][0]);
        const double b1 = std::max(m.data.plane_coords[0][0], m.data.plane_coords[1][0]);
        return (std::min(a1, b1) - std::max(a0, b0)) / (a1 - a0);
    }
    const auto overlap = OverlapPolygon(
        n.data.plane_coords, n.num_vertices, m.data.plane_coords, m.num_vertices);
    return PolygonArea(overlap) / ElementArea(n.data.plane_coords, n.num_vertices);
}

/**
 * @brief Bring the order-p elements of all face partners to this rank, each once (collective at
 *        order p >= 2)
 *
 * At order 1 a partner is its own order-p element and already carries its vertices' true DOFs,
 * so the copies are filled locally. At order p >= 2 requests go to the partners' ranks (their
 * parent index), and the answers carry the geometry and the velocity true DOFs of every node.
 * Sets MortarPartner::parent_copy.
 */
void FetchMortarParents(const PeriodicSurface& surface, MPI_Comm comm, MortarPairing& pairing) {
    std::map<std::pair<int, int>, int> copy_of_parent;
    std::map<int, std::vector<char>> requests;
    for (auto& list : pairing.face_partners) {
        for (MortarPartner& partner : list) {
            const std::pair<int, int> key = {partner.parent_rank, partner.parent_index};
            auto [it,
                  inserted] = copy_of_parent.insert({key, static_cast<int>(copy_of_parent.size())});
            if (inserted) {
                AppendToMessage(requests[key.first], key.second);
            }
            partner.parent_copy = it->second;
        }
    }
    if (surface.GetOrder() == 1) {
        pairing.mortar_parents.resize(copy_of_parent.size());
        for (const auto& list : pairing.face_partners) {
            for (const MortarPartner& partner : list) {
                MortarParentCopy& copy = pairing.mortar_parents[partner.parent_copy];
                const int nv = mfem::Geometry::NumVerts[partner.geom];
                copy.geom = partner.geom;
                copy.velocity_tdofs.resize(nv);
                for (int k = 0; k < nv; k++) {
                    copy.velocity_tdofs[partner.parent_local[k]] = partner.velocity_tdofs[k];
                }
            }
        }
        return;
    }
    const auto received = SparseExchange(comm, requests);
    std::map<int, std::vector<char>> answers;
    const auto& parents = surface.GetFaceParents();
    for (const auto& [rank, message] : received) {
        MessageReader reader(message);
        std::vector<char>& out = answers[rank];
        while (!reader.AtEnd()) {
            const int index = reader.Read<int>();
            const SurfaceParent& parent = parents[index];
            AppendToMessage(out, index);
            AppendToMessage(out, static_cast<int>(parent.geom));
            AppendToMessage(out, static_cast<int>(parent.nodes.size()));
            for (int node : parent.nodes) {
                for (int comp = 0; comp < 3; comp++) {
                    AppendToMessage(out, surface.GetVelocityTrueDof(node, comp));
                }
            }
        }
    }
    const auto replies = SparseExchange(comm, answers);
    pairing.mortar_parents.resize(copy_of_parent.size());
    for (const auto& [rank, message] : replies) {
        MessageReader reader(message);
        while (!reader.AtEnd()) {
            const int index = reader.Read<int>();
            MortarParentCopy& copy = pairing.mortar_parents[copy_of_parent.at({rank, index})];
            copy.geom = static_cast<mfem::Geometry::Type>(reader.Read<int>());
            copy.velocity_tdofs.resize(reader.Read<int>());
            for (auto& tdofs : copy.velocity_tdofs) {
                reader.Read(tdofs.data(), 3);
            }
        }
    }
}

} // namespace

std::array<double, 2> PlaneCoordinates(const double* X, bool entity_is_edge, int axis) {
    if (entity_is_edge) {
        return {X[axis], 0.0};
    }
    const auto other = PeriodicBox::OtherAxes(axis);
    return {X[other[0]], X[other[1]]};
}

MortarPairing PairMortarElements(const PeriodicBox& box,
                                 const PeriodicSurface& surface,
                                 MPI_Comm comm,
                                 int tile_elements) {
    CALI_CXX_MARK_SCOPE("periodic_mortar_pairing");
    int my_rank = 0, num_ranks = 1;
    MPI_Comm_rank(comm, &my_rank);
    MPI_Comm_size(comm, &num_ranks);
    const auto& faces = surface.GetFaceElements();
    const auto& edges = surface.GetEdgeSegments();

    // Local copies of every surface element, per problem it takes part in
    std::vector<ElementCopy> copies;
    auto add_copies = [&](const std::vector<SurfaceElement>& elements, bool is_edge) {
        for (int i = 0; i < static_cast<int>(elements.size()); i++) {
            const SurfaceElement& e = elements[i];
            const int nv = mfem::Geometry::NumVerts[e.geom];
            for (const auto& [problem, role] : ProblemsOf(is_edge, e.entity)) {
                ElementCopy c{};
                c.problem = problem;
                c.role = role;
                c.origin_rank = my_rank;
                c.origin_index = i;
                c.num_vertices = nv;
                c.data.geom = e.geom;
                if (!is_edge) {
                    c.data.parent_rank = my_rank;
                    c.data.parent_index = e.parent;
                    c.data.parent_local = e.parent_local;
                }
                for (int k = 0; k < nv; k++) {
                    const int node = e.nodes[k];
                    c.data.plane_coords[k] = PlaneCoordinates(
                        surface.GetNodeCoordinates(node), is_edge, Problems()[problem].axis);
                    for (int comp = 0; comp < 3; comp++) {
                        c.data.velocity_tdofs[k][comp] = surface.GetVelocityTrueDof(node, comp);
                    }
                }
                copies.push_back(c);
            }
        }
    };
    add_copies(faces, false);
    add_copies(edges, true);

    // Tile grids: about tile_elements elements per tile, counting the larger side (non-mortar or
    // mortar), with tiles about square in a face of any aspect ratio.
    std::array<long long, 2 * NUM_PROBLEMS> num_elements{};
    for (const ElementCopy& c : copies) {
        num_elements[2 * c.problem + c.role]++;
    }
    MPI_Allreduce(
        MPI_IN_PLACE, num_elements.data(), 2 * NUM_PROBLEMS, MPI_LONG_LONG, MPI_SUM, comm);
    std::array<TileGrid, NUM_PROBLEMS> grids;
    long long offset = 0;
    for (int p = 0; p < NUM_PROBLEMS; p++) {
        const Problem& prob = Problems()[p];
        TileGrid& g = grids[p];
        const long long larger = std::max(num_elements[2 * p], num_elements[2 * p + 1]);
        const double num_tiles = std::max(1.0, static_cast<double>(larger) / tile_elements);
        if (prob.is_edge) {
            g.lo = {box.GetLower(prob.axis), 0.0};
            g.hi = {box.GetUpper(prob.axis), 0.0};
            g.num = {static_cast<int>(std::ceil(num_tiles)), 1};
        } else {
            const auto other = PeriodicBox::OtherAxes(prob.axis);
            g.lo = {box.GetLower(other[0]), box.GetLower(other[1])};
            g.hi = {box.GetUpper(other[0]), box.GetUpper(other[1])};
            const double aspect = box.GetLength(other[0]) / box.GetLength(other[1]);
            const int nx = std::max(1, static_cast<int>(std::round(std::sqrt(num_tiles * aspect))));
            const int ny = std::max(1, static_cast<int>(std::ceil(num_tiles / nx)));
            g.num = {nx, ny};
        }
        g.offset = offset;
        offset += static_cast<long long>(g.num[0]) * g.num[1];
    }

    // Send each copy to the owners of the tiles its bounding box touches. No enlargement: the pair
    // rule below only needs the exact boxes (the lower corner of their intersection lies in both),
    // and enlarging them sends every element of a structured face to its whole 3 x 3 block of tiles
    // when element edges coincide with tile edges.
    std::map<int, std::vector<char>> to_tiles;
    for (ElementCopy c : copies) {
        const TileGrid& g = grids[c.problem];
        const PlaneBox b = BoundingBox(c.data, c.num_vertices);
        for (int i = g.TileIndex(0, b.lo[0]); i <= g.TileIndex(0, b.hi[0]); i++) {
            for (int j = g.TileIndex(1, b.lo[1]); j <= g.TileIndex(1, b.hi[1]); j++) {
                c.tile = i + g.num[0] * j;
                AppendToMessage(to_tiles[TileOwner(g.offset + c.tile, num_ranks)], c);
            }
        }
    }
    const auto at_tiles = SparseExchange(comm, to_tiles);

    // Tile owner: test all non-mortar / mortar pairs of each tile
    std::map<std::array<int, 2>, std::array<std::vector<ElementCopy>, 2>> tiles;
    for (const auto& [src, message] : at_tiles) {
        MessageReader reader(message);
        while (!reader.AtEnd()) {
            const auto c = reader.Read<ElementCopy>();
            tiles[{c.problem, c.tile}][c.role].push_back(c);
        }
    }
    long long max_tile = 0;
    for (const auto& [key, sides] : tiles) {
        max_tile = std::max(max_tile, static_cast<long long>(sides[0].size() + sides[1].size()));
    }
    long long copies_sent = 0;
    for (const auto& [dest, message] : to_tiles) {
        copies_sent += static_cast<long long>(message.size() / sizeof(ElementCopy));
    }
    std::map<int, std::vector<char>> replies;
    for (const auto& [key, sides] : tiles) {
        const int p = key[0];
        const TileGrid& g = grids[p];
        const bool is_edge = Problems()[p].is_edge;
        for (const ElementCopy& n : sides[NONMORTAR]) {
            const PlaneBox bn = BoundingBox(n.data, n.num_vertices);
            for (const ElementCopy& m : sides[MORTAR]) {
                const PlaneBox bm = BoundingBox(m.data, m.num_vertices);
                bool touch = true;
                std::array<double, 2> corner;
                for (int d = 0; d < 2; d++) {
                    touch = touch && bn.lo[d] <= bm.hi[d] && bm.lo[d] <= bn.hi[d];
                    corner[d] = std::max(bn.lo[d], bm.lo[d]);
                }
                // Handle the pair only in the tile holding the lower corner of the box overlap
                if (!touch ||
                    g.TileIndex(0, corner[0]) + g.num[0] * g.TileIndex(1, corner[1]) != key[1]) {
                    continue;
                }
                if (RelativeOverlap(n, m, is_edge) <= MIN_RELATIVE_OVERLAP) {
                    continue;
                }
                std::vector<char>& reply = replies[n.origin_rank];
                AppendToMessage(reply, static_cast<int>(is_edge));
                AppendToMessage(reply, n.origin_index);
                AppendToMessage(reply, m.data);
            }
        }
    }
    const auto answers = SparseExchange(comm, replies);

    MortarPairing pairing;
    MPI_Allreduce(&max_tile, &pairing.max_tile_elements, 1, MPI_LONG_LONG, MPI_MAX, comm);
    pairing.copies_sent = copies_sent;
    pairing.face_partners.resize(faces.size());
    pairing.edge_partners.resize(edges.size());
    for (const auto& [src, message] : answers) {
        MessageReader reader(message);
        while (!reader.AtEnd()) {
            const int is_edge = reader.Read<int>();
            const int index = reader.Read<int>();
            const auto partner = reader.Read<MortarPartner>();
            (is_edge ? pairing.edge_partners : pairing.face_partners)[index].push_back(partner);
        }
    }
    FetchMortarParents(surface, comm, pairing);
    // Same order whatever the number of ranks: sort partners by their vertex coordinates
    auto by_coords = [](const MortarPartner& a, const MortarPartner& b) {
        return a.plane_coords < b.plane_coords;
    };
    for (auto* lists : {&pairing.face_partners, &pairing.edge_partners}) {
        for (auto& list : *lists) {
            std::sort(list.begin(), list.end(), by_coords);
        }
    }
    return pairing;
}

} // namespace exaconstit::periodic
