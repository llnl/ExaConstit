#pragma once

#include "mfem.hpp"

/**
 * @file block_vector_utils.hpp
 * @brief Copies between a vector and one block of a [v; lambda] vector
 *
 * The periodic saddle-point system works on [v; lambda]. Its code never views a block
 * (`MakeRef`, `BlockVector::GetBlock()`): ExaConstit sets a device memory type even on CPU-only
 * runs, and MFEM's memory manager then refuses alias copies (`operator=` into a view,
 * `SyncAliasMemory`); on a device, a view's validity flags are easy to get wrong. Blocks are
 * copied with these small device kernels on the whole vector instead, which go through the
 * memory manager's Read / Write and are correct on the host, a GPU and MFEM's debug device.
 */

namespace exaconstit::periodic {

/// full[offset + i] = part[i] for i < part.Size()
inline void CopyIntoBlock(mfem::Vector& full, int offset, const mfem::Vector& part) {
    const auto src = part.Read();
    auto dst = full.ReadWrite();
    mfem::forall(part.Size(), [=] MFEM_HOST_DEVICE(int i) {
        dst[offset + i] = src[i];
    });
}

/// part[i] = full[offset + i] for i < part.Size()
inline void CopyFromBlock(const mfem::Vector& full, int offset, mfem::Vector& part) {
    const auto src = full.Read();
    auto dst = part.Write();
    mfem::forall(part.Size(), [=] MFEM_HOST_DEVICE(int i) {
        dst[i] = src[offset + i];
    });
}

} // namespace exaconstit::periodic
