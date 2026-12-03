#include "utilities/memory_report.hpp"

#ifdef HAVE_CALIPER
#include "caliper/Caliper.h"
#endif

#include <algorithm>
#include <iomanip>
#include <ostream>

#include <sys/resource.h>

namespace exaconstit::memory {

bool CaliperIsRunning() {
#ifdef HAVE_CALIPER
    for (const auto& channel : cali::Caliper::instance().get_all_channels()) {
        if (channel.is_active()) {
            return true;
        }
    }
#endif
    return false;
}

long PeakResidentKb() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
}

double DeviceMemoryInUseBytes() {
#if defined(MFEM_USE_CUDA)
    if (mfem::Device::Allows(mfem::Backend::CUDA_MASK)) {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            return static_cast<double>(total_bytes - free_bytes);
        }
    }
#elif defined(MFEM_USE_HIP)
    if (mfem::Device::Allows(mfem::Backend::HIP_MASK)) {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
            return static_cast<double>(total_bytes - free_bytes);
        }
    }
#endif
    return -1.0;
}

std::size_t SparseMatrixBytes(const mfem::SparseMatrix* A) {
    if (A == nullptr) {
        return 0;
    }
    if (!A->Finalized()) {
        // The list-of-lists form before Finalize(): count the entries as CSR would
        return static_cast<std::size_t>(A->NumNonZeroElems()) * (sizeof(double) + sizeof(int));
    }
    return static_cast<std::size_t>(A->NumNonZeroElems()) * (sizeof(double) + sizeof(int)) +
           static_cast<std::size_t>(A->Height() + 1) * sizeof(int);
}

std::size_t ParCSRMatrixBytes(hypre_ParCSRMatrix* h) {
    if (h == nullptr) {
        return 0;
    }
    std::size_t bytes = 0;
    for (hypre_CSRMatrix* block : {hypre_ParCSRMatrixDiag(h),
                                   hypre_ParCSRMatrixOffd(h),
                                   hypre_ParCSRMatrixDiagT(h),
                                   hypre_ParCSRMatrixOffdT(h)}) {
        if (block == nullptr) {
            continue;
        }
        const std::size_t nnz = static_cast<std::size_t>(hypre_CSRMatrixNumNonzeros(block));
        const std::size_t rows = static_cast<std::size_t>(hypre_CSRMatrixNumRows(block));
        bytes += nnz * (sizeof(HYPRE_Complex) + sizeof(HYPRE_Int)) + (rows + 1) * sizeof(HYPRE_Int);
    }
    if (hypre_ParCSRMatrixOffd(h) != nullptr) {
        bytes += static_cast<std::size_t>(hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(h))) *
                 sizeof(HYPRE_BigInt);
    }
    if (hypre_ParCSRCommPkg* pkg = hypre_ParCSRMatrixCommPkg(h)) {
        const int sends = hypre_ParCSRCommPkgNumSends(pkg);
        bytes += static_cast<std::size_t>(hypre_ParCSRCommPkgSendMapStart(pkg, sends)) *
                 sizeof(HYPRE_Int);
    }
    return bytes;
}

std::size_t HypreMatrixBytes(const mfem::HypreParMatrix* A) {
    if (A == nullptr) {
        return 0;
    }
    return ParCSRMatrixBytes(*const_cast<mfem::HypreParMatrix*>(A));
}

std::size_t BoomerAMGBytes(const mfem::HypreBoomerAMG& amg) {
    auto* data = reinterpret_cast<hypre_ParAMGData*>(static_cast<HYPRE_Solver>(amg));
    if (data == nullptr || hypre_ParAMGDataAArray(data) == nullptr) {
        return 0;
    }
    const int levels = hypre_ParAMGDataNumLevels(data);
    hypre_ParCSRMatrix** A = hypre_ParAMGDataAArray(data);
    hypre_ParCSRMatrix** P = hypre_ParAMGDataPArray(data);
    hypre_ParCSRMatrix** R = hypre_ParAMGDataRArray(data);
    hypre_ParVector** F = hypre_ParAMGDataFArray(data);
    hypre_ParVector** U = hypre_ParAMGDataUArray(data);
    const auto vector_bytes = [](hypre_ParVector* v) -> std::size_t {
        if (v == nullptr || hypre_ParVectorLocalVector(v) == nullptr) {
            return 0;
        }
        return static_cast<std::size_t>(hypre_VectorSize(hypre_ParVectorLocalVector(v))) *
               sizeof(HYPRE_Complex);
    };
    std::size_t bytes = 0;
    for (int l = 0; l < levels; l++) {
        if (l > 0) {
            bytes += ParCSRMatrixBytes(A[l]);
            bytes += (F ? vector_bytes(F[l]) : 0) + (U ? vector_bytes(U[l]) : 0);
        }
        if (l + 1 < levels) {
            bytes += P ? ParCSRMatrixBytes(P[l]) : 0;
            // R[l] is P[l] itself when hypre restricts with P^T
            if (R && R[l] != nullptr && (!P || R[l] != P[l])) {
                bytes += ParCSRMatrixBytes(R[l]);
            }
        }
    }
    return bytes;
}

std::size_t MeshBytesEstimate(const mfem::Mesh& mesh) {
    // Each Element object: its vtable, attribute and geometry (sizeof(mfem::Element)) and its
    // vertex indices
    const auto element_bytes = [](const mfem::Element* el) -> std::size_t {
        return el == nullptr ? 0
                             : sizeof(mfem::Element) +
                                   static_cast<std::size_t>(el->GetNVertices()) * sizeof(int);
    };
    std::size_t bytes = static_cast<std::size_t>(mesh.GetNV()) * sizeof(mfem::Vertex);
    for (int e = 0; e < mesh.GetNE(); e++) {
        const mfem::Element* el = mesh.GetElement(e);
        // Element pointer, its entries in the element-to-edge and element-to-face tables
        bytes += element_bytes(el) + sizeof(void*) +
                 static_cast<std::size_t>(el->GetNEdges() + el->GetNFaces()) * sizeof(int);
    }
    for (int b = 0; b < mesh.GetNBE(); b++) {
        bytes += element_bytes(mesh.GetBdrElement(b)) + sizeof(void*);
    }
    // Faces: the face element and its FaceInfo (six ints)
    if (mesh.Dimension() > 1 && mesh.GetNFaces() > 0) {
        const mfem::Element* face = mesh.GetFace(0);
        bytes += static_cast<std::size_t>(mesh.GetNFaces()) *
                 (element_bytes(face) + sizeof(void*) + 6 * sizeof(int));
    }
    if (const mfem::GridFunction* nodes = mesh.GetNodes()) {
        bytes += VectorBytes(*nodes);
    }
    return bytes;
}

std::size_t FiniteElementSpaceBytes(const mfem::ParFiniteElementSpace& fes,
                                    bool with_parallel_maps) {
    std::size_t bytes = fes.GetElementToDofTable().MemoryUsage();
    if (with_parallel_maps) {
        bytes += HypreMatrixBytes(fes.Dof_TrueDof_Matrix());
        bytes += SparseMatrixBytes(fes.GetRestrictionMatrix());
        // Native-ordering element restriction: offsets (one per L-DOF + 1), indices and gather
        // map (one each per E-vector entry)
        const std::size_t e_size = static_cast<std::size_t>(fes.GetNE()) *
                                   (fes.GetNE() > 0 ? fes.GetFE(0)->GetDof() : 0);
        bytes += (static_cast<std::size_t>(fes.GetNDofs()) + 1 + 2 * e_size) * sizeof(int);
    }
    return bytes;
}

int KrylovWorkVectorCount(const mfem::Solver* solver) {
    constexpr int GMRES_DEFAULT_KDIM = 50; // mfem::GMRESSolver's m
    if (dynamic_cast<const mfem::CGSolver*>(solver)) {
        return 3;
    }
    if (dynamic_cast<const mfem::MINRESSolver*>(solver)) {
        return 6;
    }
    if (dynamic_cast<const mfem::BiCGSTABSolver*>(solver)) {
        return 8;
    }
    if (dynamic_cast<const mfem::GMRESSolver*>(solver)) {
        return GMRES_DEFAULT_KDIM + 3;
    }
    if (dynamic_cast<const mfem::FGMRESSolver*>(solver)) {
        return 2 * (GMRES_DEFAULT_KDIM + 1) + 1;
    }
    return -1;
}

void MemoryReport::AddBytes(const std::string& label, double bytes) {
    m_lines.push_back({label, Kind::BYTES, bytes});
}

void MemoryReport::AddCount(const std::string& label, double count) {
    m_lines.push_back({label, Kind::COUNT, count});
}

void MemoryReport::AddNotCounted(const std::string& label) {
    m_lines.push_back({label, Kind::NOT_COUNTED, 0.0});
}

void MemoryReport::AddHeading(const std::string& heading) {
    m_lines.push_back({heading, Kind::HEADING, 0.0});
}

void MemoryReport::Print(MPI_Comm comm, std::ostream& os, const std::string& title) const {
    constexpr double MIB = 1024.0 * 1024.0;
    const int n = static_cast<int>(m_lines.size());
    // One MAX over [x, -x] gives the maximum and the minimum, one SUM the mean
    std::vector<double> local(2 * n), extremes(2 * n), sum(n);
    for (int i = 0; i < n; i++) {
        const double v = m_lines[i].kind == Kind::BYTES ? m_lines[i].value / MIB : m_lines[i].value;
        local[i] = v;
        local[n + i] = -v;
    }
    MPI_Reduce(local.data(), extremes.data(), 2 * n, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(local.data(), sum.data(), n, MPI_DOUBLE, MPI_SUM, 0, comm);
    int rank = 0, num_ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &num_ranks);
    if (rank != 0) {
        return;
    }
    std::size_t width = 0;
    for (const Line& line : m_lines) {
        if (line.kind != Kind::HEADING) {
            width = std::max(width, line.label.size() + (line.kind == Kind::BYTES ? 6 : 0));
        }
    }
    const auto flags = os.flags();
    const auto precision = os.precision();
    os << title << " (min / mean / max over " << num_ranks << " ranks; MiB = 2^20 bytes):\n";
    for (int i = 0; i < n; i++) {
        const Line& line = m_lines[i];
        if (line.kind == Kind::HEADING) {
            os << "  " << line.label << "\n";
            continue;
        }
        const std::string label = line.kind == Kind::BYTES ? line.label + " (MiB)" : line.label;
        os << "    " << std::left << std::setw(static_cast<int>(width)) << label << std::right;
        if (line.kind == Kind::NOT_COUNTED) {
            os << "  not counted\n";
            continue;
        }
        os << std::fixed << std::setprecision(line.kind == Kind::BYTES ? 2 : 0) << "  "
           << std::setw(10) << -extremes[n + i] << " / " << std::setw(10) << sum[i] / num_ranks
           << " / " << std::setw(10) << extremes[i] << "\n";
    }
    os.flags(flags);
    os.precision(precision);
    os << std::flush;
}

} // namespace exaconstit::memory
