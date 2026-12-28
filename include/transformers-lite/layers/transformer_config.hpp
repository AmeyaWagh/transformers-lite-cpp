#pragma once
#include "../core/rope.hpp"

namespace transformers_lite {

/** @brief Sizes of a Transformer. */
struct TransformerConfig {
    int embed_dim;    // size of each token's vector
    int hidden_dim;   // hidden size of the feed-forward layers
    int num_layers;   // number of TransformerBlocks
    int num_heads;    // number of query heads
    int num_kv_heads; // number of key/value heads; fewer than num_heads gives grouped-query attention
    int vocab_size;   // number of tokens
    int seq_len;      // maximum sequence length
    RopeConfig rope = {};
    float norm_eps = 1e-5F; // see RMSNorm
};

} // namespace transformers_lite
