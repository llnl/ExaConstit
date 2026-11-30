#include "periodic_bcs/block_vector_utils.hpp"

namespace exaconstit::periodic {

void CopyIntoBlock(mfem::Vector& full, int offset, const mfem::Vector& part) {
    const auto src = part.Read();
    auto dst = full.ReadWrite();
    mfem::forall(part.Size(), [=] MFEM_HOST_DEVICE(int i) {
        dst[offset + i] = src[i];
    });
}

void CopyFromBlock(const mfem::Vector& full, int offset, mfem::Vector& part) {
    const auto src = full.Read();
    auto dst = part.Write();
    mfem::forall(part.Size(), [=] MFEM_HOST_DEVICE(int i) {
        dst[i] = src[offset + i];
    });
}

} // namespace exaconstit::periodic
