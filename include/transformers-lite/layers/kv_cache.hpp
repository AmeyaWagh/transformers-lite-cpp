#pragma once
#include <cstddef>

#include "../core/tensor.hpp"

namespace transformers_lite {

/**
 * @brief Keys and values of the positions one attention layer has processed, for one sequence or a batch of them.
 *
 * Owned by the caller and passed to forward(), so one set of weights can serve several sequences.
 * Rows are uninitialized until forward() writes them, so positions must be fed in order from 0.
 * To start a new sequence, start again at position 0. Copy-construct a cache to branch a sequence.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam T datatype
 */
template <class Device, class T>
struct KVCache {
    Tensor<Device, T> keys;   // (batch, seq_len, kv_dim), RoPE already applied
    Tensor<Device, T> values; // (batch, seq_len, kv_dim)

    /**
     * @brief Allocate a cache.
     *
     * @param seqLen maximum sequence length
     * @param kvDim key/value dimension per position
     * @param batchSize number of sequences, which all advance together
     */
    KVCache(size_t seqLen, size_t kvDim, size_t batchSize = 1) : keys(Shape(batchSize, seqLen, kvDim)), values(Shape(batchSize, seqLen, kvDim)) {}

    /** @brief Number of sequences. */
    [[nodiscard]] auto batchSize() const -> size_t { return keys.shape()[0]; }

    /** @brief Maximum sequence length. */
    [[nodiscard]] auto seqLen() const -> size_t { return keys.shape()[1]; }
};

} // namespace transformers_lite
