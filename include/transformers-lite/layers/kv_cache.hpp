#pragma once
#include <cstddef>

#include "../core/tensor.hpp"

namespace transformers_lite {

/**
 * @brief Keys and values of the positions one attention layer has processed for one sequence.
 *
 * Owned by the caller and passed to forward(), so one set of weights can serve several sequences.
 * Rows are uninitialized until forward() writes them, so positions must be fed in order from 0.
 * To start a new sequence, start again at position 0. Copy-construct a cache to branch a sequence.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> struct KVCache {
    Tensor<COMPUTE, T> keys;   // (seq_len, kv_dim), RoPE already applied
    Tensor<COMPUTE, T> values; // (seq_len, kv_dim)

    /**
     * @brief Allocate a cache.
     *
     * @param seqLen maximum sequence length
     * @param kvDim key/value dimension per position
     */
    KVCache(size_t seqLen, size_t kvDim) : keys(Shape(seqLen, kvDim)), values(Shape(seqLen, kvDim)) {}
};

} // namespace transformers_lite
