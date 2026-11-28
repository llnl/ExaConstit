#pragma once

#include "mfem.hpp"

#include <cstring>
#include <map>
#include <type_traits>
#include <vector>

/**
 * @file sparse_exchange.hpp
 * @brief Send messages to a few ranks without telling the receivers in advance
 *
 * Setup of the periodic constraints moves boundary element data to the ranks that need it (a
 * "rendezvous": each element goes to the rank responsible for the part of the face it covers, and
 * the answers go back to the element's owner). Each rank talks to a handful of others, and nobody
 * knows beforehand who will send to it. `MPI_Alltoallv` would solve this, but it needs arrays of
 * size P (the number of ranks) on every rank and an exchange of counts with every rank, which does
 * not scale to thousands of ranks.
 *
 * SparseExchange uses the non-blocking consensus algorithm (NBX) of Hoefler, Siebert and Lumsdaine,
 * "Scalable communication protocols for dynamic sparse data exchange", PPoPP 2010
 * (doi:10.1145/1693453.1693476):
 * 1. post a synchronous send (`MPI_Issend`) to every destination;
 * 2. receive any message that arrives (`MPI_Iprobe` + `MPI_Recv`);
 * 3. once all of this rank's sends have been received (a synchronous send completes only then),
 *    enter a non-blocking barrier (`MPI_Ibarrier`);
 * 4. keep receiving until the barrier completes: by then every rank's sends have been received.
 * Memory and messages per rank are proportional to the number of ranks it actually talks to.
 */

namespace exaconstit::periodic {

/**
 * @brief Deliver byte messages to arbitrary ranks (collective, NBX)
 *
 * @param comm  Communicator. All ranks of it must call SparseExchange, also those that send
 *              nothing. Use a communicator reserved for this purpose (e.g. an `MPI_Comm_dup`), so
 * the probes cannot pick up unrelated messages.
 * @param sends Message for each destination rank. Empty messages are not sent. A rank may send to
 *              itself; that message is moved, not communicated.
 * @return The messages received, keyed by source rank (one message per sending rank)
 */
std::map<int, std::vector<char>> SparseExchange(MPI_Comm comm,
                                                const std::map<int, std::vector<char>>& sends);

/**
 * @brief Append plain values to a byte message
 *
 * The values are copied byte by byte, so T must be trivially copyable (numbers, or structs of
 * numbers). Readers use MessageReader with the same sequence of types.
 */
template <typename T>
void AppendToMessage(std::vector<char>& message, const T* values, size_t count) {
    static_assert(std::is_trivially_copyable_v<T>, "Messages hold trivially copyable values");
    const char* bytes = reinterpret_cast<const char*>(values);
    message.insert(message.end(), bytes, bytes + count * sizeof(T));
}

/// Append one value to a byte message
template <typename T>
void AppendToMessage(std::vector<char>& message, const T& value) {
    AppendToMessage(message, &value, 1);
}

/// Reads values back from a message in the order they were appended
class MessageReader {
public:
    explicit MessageReader(const std::vector<char>& message) : m_message(message) {}

    /// Copy the next `count` values of type T into `values`
    template <typename T>
    void Read(T* values, size_t count) {
        static_assert(std::is_trivially_copyable_v<T>, "Messages hold trivially copyable values");
        const size_t bytes = count * sizeof(T);
        MFEM_VERIFY(m_position + bytes <= m_message.size(), "Read past the end of a message");
        std::memcpy(values, m_message.data() + m_position, bytes);
        m_position += bytes;
    }

    /// The next value of type T
    template <typename T>
    T Read() {
        T value;
        Read(&value, 1);
        return value;
    }

    /// True when every byte has been read
    bool AtEnd() const {
        return m_position == m_message.size();
    }

private:
    /// The message being read (not owned)
    const std::vector<char>& m_message;
    /// Offset of the next unread byte
    size_t m_position = 0;
};

} // namespace exaconstit::periodic
