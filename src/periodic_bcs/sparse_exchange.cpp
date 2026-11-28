#include "periodic_bcs/sparse_exchange.hpp"

#include "utilities/mechanics_log.hpp"

#include <limits>

namespace exaconstit::periodic {

std::map<int, std::vector<char>> SparseExchange(MPI_Comm parent_comm,
                                                const std::map<int, std::vector<char>>& sends) {
    CALI_CXX_MARK_SCOPE("periodic_sparse_exchange");
    // A private communicator per call. Without it, a rank whose barrier has completed can start
    // the next exchange and send while a slower rank is still probing in this one, which would then
    // receive the next exchange's message here (found in the phase 3 review, reproduced at np 4).
    MPI_Comm comm;
    MPI_Comm_dup(parent_comm, &comm);
    constexpr int TAG = 0;
    int my_rank = 0;
    MPI_Comm_rank(comm, &my_rank);

    std::map<int, std::vector<char>> received;
    std::vector<MPI_Request> send_requests;
    send_requests.reserve(sends.size());
    for (const auto& [dest, message] : sends) {
        if (message.empty()) {
            continue;
        }
        if (dest == my_rank) {
            received[my_rank] = message;
            continue;
        }
        MFEM_VERIFY(message.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                    "SparseExchange message larger than 2 GB");
        send_requests.emplace_back();
        MPI_Issend(message.data(),
                   static_cast<int>(message.size()),
                   MPI_BYTE,
                   dest,
                   TAG,
                   comm,
                   &send_requests.back());
    }

    MPI_Request barrier = MPI_REQUEST_NULL;
    bool barrier_active = false;
    while (true) {
        int arrived = 0;
        MPI_Status status;
        MPI_Iprobe(MPI_ANY_SOURCE, TAG, comm, &arrived, &status);
        if (arrived) {
            int bytes = 0;
            MPI_Get_count(&status, MPI_BYTE, &bytes);
            std::vector<char>& buffer = received[status.MPI_SOURCE];
            MFEM_VERIFY(buffer.empty(),
                        "SparseExchange: two messages from rank " << status.MPI_SOURCE);
            buffer.resize(bytes);
            MPI_Recv(
                buffer.data(), bytes, MPI_BYTE, status.MPI_SOURCE, TAG, comm, MPI_STATUS_IGNORE);
        }
        if (barrier_active) {
            int done = 0;
            MPI_Test(&barrier, &done, MPI_STATUS_IGNORE);
            if (done) {
                break;
            }
        } else {
            int all_sent = 0;
            MPI_Testall(static_cast<int>(send_requests.size()),
                        send_requests.data(),
                        &all_sent,
                        MPI_STATUSES_IGNORE);
            if (all_sent) {
                MPI_Ibarrier(comm, &barrier);
                barrier_active = true;
            }
        }
    }
    MPI_Comm_free(&comm);
    return received;
}

} // namespace exaconstit::periodic
