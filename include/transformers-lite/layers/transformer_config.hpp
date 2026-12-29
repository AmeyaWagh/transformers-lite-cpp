#pragma once
#include "../core/rope.hpp"

namespace transformers_lite {

/** @brief Sizes of a Transformer. */
struct TransformerConfig {
    int embed_dim = 0;    // size of each token's vector
    int hidden_dim = 0;   // hidden size of the feed-forward layers
    int num_layers = 0;   // number of TransformerBlocks
    int num_heads = 0;    // number of query heads
    int num_kv_heads = 0; // number of key/value heads; fewer than num_heads gives grouped-query attention
    int vocab_size = 0;   // number of tokens
    int seq_len = 0;      // maximum sequence length
    RopeConfig rope = {};
    float norm_eps = 1e-5F; // see RMSNorm
};

} // namespace transformers_lite
