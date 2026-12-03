#pragma once

#include "mfem.hpp"

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

/**
 * @file memory_report.hpp
 * @brief The per-rank memory report of performance runs: byte counts of MFEM and hypre objects,
 *        the peak resident memory, the device memory in use, and a min / mean / max table over
 *        the ranks
 *
 * SystemDriver prints the report once, after the first converged step, and only when
 * CaliperIsRunning() (a performance-metrics run); otherwise nothing is counted or reduced.
 * The counts are of what the objects hold (allocations, `Capacity()`), read from sizes only, so
 * they work in either memory space and cost no device transfers. Where MFEM keeps no size of its
 * own (the mesh), the count is an estimate from the entity counts; such lines say "estimate".
 *
 * @ingroup ExaConstit_utilities
 */

namespace exaconstit::memory {

/**
 * @brief Whether Caliper is collecting data for this run: ExaConstit was built with Caliper
 *        (`ENABLE_CALIPER`, which defines `HAVE_CALIPER`) and at least one Caliper channel is
 *        active
 *
 * ExaConstit initializes Caliper with `CALI_INIT` (mechanics_driver.cpp) and does not create
 * channels itself, so a channel exists only when the user configured one: `CALI_CONFIG` (for
 * example `CALI_CONFIG=runtime-report`), `CALI_SERVICES_ENABLE`, or a `caliper.config` file.
 * Without any of them Caliper creates no channel and this returns false. Always false in a
 * build without Caliper. Local (no communication): every rank sees the same Caliper
 * configuration, as Caliper's own MPI reports also require.
 */
bool CaliperIsRunning();

/// Peak resident memory of this process (kB; getrusage() reports kB on Linux)
long PeakResidentKb();

/**
 * @brief Device memory in use on this rank's GPU (bytes), or -1 when MFEM runs on the host
 *
 * cudaMemGetInfo() / hipMemGetInfo(): total minus free, so it includes the other processes on
 * the same GPU (ranks sharing a device all see their sum).
 */
double DeviceMemoryInUseBytes();

/// Bytes of a vector's allocation
inline std::size_t VectorBytes(const mfem::Vector& v) {
    return static_cast<std::size_t>(v.Capacity()) * sizeof(double);
}

/// Bytes of a CSR sparse matrix (values, column indices, row offsets); 0 for a null pointer
std::size_t SparseMatrixBytes(const mfem::SparseMatrix* A);

/**
 * @brief Bytes a hypre matrix holds on this rank: the diag and offd CSR arrays (values, column
 *        indices, row offsets), the local transposes of both that hypre keeps once the matrix
 *        has been applied transposed on a GPU (`hypre_ParCSRMatrixLocalTranspose()`), the offd
 *        column map and the send map of the communication package
 *
 * Reads only sizes, so the matrix may live in either memory space. A null pointer counts 0.
 * Not counted: the communication package's receive-side arrays and hypre's device buffers.
 */
std::size_t ParCSRMatrixBytes(hypre_ParCSRMatrix* A);

/// ParCSRMatrixBytes() of a HypreParMatrix (0 for a null pointer)
std::size_t HypreMatrixBytes(const mfem::HypreParMatrix* A);

/**
 * @brief Bytes of a set-up BoomerAMG hierarchy below the finest level: the coarse operators,
 *        the interpolation and (when separate) restriction matrices, and the coarse-level
 *        vectors; 0 before the setup
 *
 * The finest operator is the matrix the solver was given (counted with it). Not counted: the
 * smoother and coarse-solver data, the C/F markers and hypre's device buffers.
 */
std::size_t BoomerAMGBytes(const mfem::HypreBoomerAMG& amg);

/**
 * @brief Estimate of the bytes a mesh holds: vertices, elements, boundary elements and faces
 *        (their vertex lists and objects), the element-to-edge and element-to-face tables and
 *        the node coordinates
 *
 * MFEM keeps no total of its own. Not counted: the shared-entity lists and face-neighbor data of
 * a ParMesh, and the NCMesh of a non-conforming mesh.
 */
std::size_t MeshBytesEstimate(const mfem::Mesh& mesh);

/**
 * @brief Bytes of a finite element space: its element-to-DOF table and, with
 *        `with_parallel_maps`, the prolongation P, the restriction R and the native-ordering
 *        element restriction
 *
 * Pass `with_parallel_maps` only for a space whose P exists already (the solution space): P is
 * built on first use, collectively, and this must not build it.
 */
std::size_t FiniteElementSpaceBytes(const mfem::ParFiniteElementSpace& fes,
                                    bool with_parallel_maps);

/**
 * @brief Number of solution-sized work vectors of an MFEM Krylov solver (CG 3, MINRES 6,
 *        BiCGSTAB 8, GMRES / FGMRES their Krylov dimension + 3 at MFEM's default dimension 50,
 *        allocated for each solve); -1 for any other solver
 */
int KrylovWorkVectorCount(const mfem::Solver* solver);

/**
 * @brief Table of per-rank values printed as min / mean / max over the ranks
 *
 * Lines are byte counts (printed in MiB), plain counts, or "not counted" markers. Print()
 * reduces all values with two MPI_Reduce calls of one small array and writes the table on rank
 * 0. Every rank must add the same lines in the same order.
 */
class MemoryReport {
public:
    /// A line in bytes (printed in MiB)
    void AddBytes(const std::string& label, double bytes);
    /// A line that is a count (DOFs, elements, ...)
    void AddCount(const std::string& label, double count);
    /// A line printed as "not counted" (no value; the same on every rank)
    void AddNotCounted(const std::string& label);
    /// A heading line that groups the lines after it
    void AddHeading(const std::string& heading);

    /**
     * @brief Reduce over `comm` and write the table to `os` on rank 0 (collective)
     *
     * @param comm  Communicator of the ranks to reduce over
     * @param os    Stream written on rank 0 only
     * @param title First line of the table
     */
    void Print(MPI_Comm comm, std::ostream& os, const std::string& title) const;

private:
    enum class Kind { BYTES, COUNT, NOT_COUNTED, HEADING };
    struct Line {
        std::string label;
        Kind kind;
        double value;
    };
    std::vector<Line> m_lines;
};

} // namespace exaconstit::memory
