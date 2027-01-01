#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <transformers-lite/core/init.hpp>
#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/state_dict.hpp>
#include <transformers-lite/core/tensor.hpp>
#include <transformers-lite/layers/transformer.hpp>

namespace py = pybind11;
using namespace transformers_lite;

namespace {

using FloatTensor = Tensor<CPU, float>;

// ── Tensor conversion ─────────────────────────────────────────────────────────

/** @brief Copy a float32 array of any memory layout into a tensor that owns its data. */
FloatTensor tensorFromArray(const py::array &array) {
    if (!py::isinstance<py::array_t<float>>(array)) {
        throw py::type_error("Tensor requires a float32 array, got dtype " + py::str(array.dtype()).cast<std::string>());
    }
    if (array.size() == 0) {
        throw py::value_error("Tensor does not support empty arrays");
    }
    const auto contiguous = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(array);
    if (!contiguous) {
        throw py::error_already_set();
    }
    FloatTensor tensor(Shape(std::vector<size_t>(array.shape(), array.shape() + array.ndim())));
    tensor.copyFrom(contiguous.data(), tensor.size());
    return tensor;
}

py::tuple shapeTuple(const FloatTensor &tensor) {
    return {py::cast(tensor.shape().shapeVec())};
}

/** @brief Wrap the tensor's memory in an array; `owner` keeps the tensor alive as long as the array. */
py::array_t<float> arrayView(const py::object &owner) {
    auto &tensor = owner.cast<FloatTensor &>();
    std::vector<py::ssize_t> strides; // NumPy counts bytes
    for (const size_t stride : tensor.shape().strideVec()) {
        strides.push_back(static_cast<py::ssize_t>(stride * sizeof(float)));
    }
    return {tensor.shape().shapeVec(), std::move(strides), tensor.data(), owner};
}

// ── Validation ────────────────────────────────────────────────────────────────
// The library only checks shapes with assert(), if at all, so everything reachable from Python is checked here.

std::string str(const Shape &shape) {
    std::ostringstream out;
    out << shape;
    return out.str();
}

void require(bool condition, const std::string &message) {
    if (!condition) {
        throw py::value_error(message);
    }
}

void requireShape(const std::string &name, const FloatTensor &tensor, const Shape &expected) {
    require(tensor.shape() == expected, name + " must have shape " + str(expected) + ", got " + str(tensor.shape()));
}

void requireRank(const std::string &name, const FloatTensor &tensor, size_t rank) {
    require(tensor.shape().numDims() == rank, name + " must be " + std::to_string(rank) + "-dimensional, got shape " + str(tensor.shape()));
}

void requireLastDim(const std::string &name, const FloatTensor &tensor, size_t size) {
    const Shape &shape = tensor.shape();
    require(!shape.isScalar() && shape[shape.numDims() - 1] == size, name + " must have shape (..., " + std::to_string(size) + "), got shape " + str(shape));
}

void requireIndex(const std::string &name, int index, size_t size) {
    if (index < 0 || static_cast<size_t>(index) >= size) {
        throw py::index_error(name + " " + std::to_string(index) + " is out of range [0, " + std::to_string(size) + ")");
    }
}

/** headDim is 0 for embedDim / numHeads. */
void requireHeads(int embedDim, int numHeads, int numKvHeads, int headDim) {
    require(numHeads > 0 && numKvHeads > 0, "num_heads and num_kv_heads must be positive");
    require(numHeads % numKvHeads == 0, "num_heads must be divisible by num_kv_heads");
    require(headDim >= 0, "head_dim must not be negative");
    require(headDim > 0 || embedDim % numHeads == 0, "embed_dim must be divisible by num_heads, unless head_dim is given");
    require((headDim > 0 ? headDim : embedDim / numHeads) % 2 == 0, "head_dim must be even for RoPE");
}

// ── Views ─────────────────────────────────────────────────────────────────────
// These borrow the tensor's memory, so their bindings use keep_alive to keep the original tensor alive.

/** @brief Check a dimension index; negative ones count from the end, as in PyTorch. */
size_t checkedDim(const FloatTensor &tensor, int dim) {
    const auto rank = static_cast<int>(tensor.shape().numDims());
    if (dim < -rank || dim >= rank) {
        throw py::index_error("dimension " + std::to_string(dim) + " is out of range for shape " + str(tensor.shape()));
    }
    return static_cast<size_t>(dim < 0 ? dim + rank : dim);
}

FloatTensor pyTranspose(const FloatTensor &self, int dim0, int dim1) {
    return {self.transpose(checkedDim(self, dim0), checkedDim(self, dim1))};
}

FloatTensor pyNarrow(const FloatTensor &self, int dim, int start, int length) {
    const size_t axis = checkedDim(self, dim);
    require(start >= 0, "start must not be negative");
    require(length > 0, "length must be positive: empty tensors are not supported");
    return {self.narrow(axis, static_cast<size_t>(start), static_cast<size_t>(length))};
}

FloatTensor pyView(const FloatTensor &self, const py::args &dims) {
    std::vector<size_t> shape;
    for (const auto &dim : dims) {
        const int size = dim.cast<int>();
        require(size > 0, "view dimensions must be positive");
        shape.push_back(static_cast<size_t>(size));
    }
    return {self.view(Shape(shape))};
}

FloatTensor pyUnflatten(const FloatTensor &self, int dim, const std::vector<int> &sizes) {
    require(std::ranges::all_of(sizes, [](int size) { return size > 0; }), "sizes must be positive");
    checkedDim(self, dim);
    return {self.unflatten(dim, Shape(std::vector<size_t>(sizes.begin(), sizes.end())))};
}

FloatTensor pyFlatten(const FloatTensor &self, int startDim, int endDim) {
    require(checkedDim(self, startDim) <= checkedDim(self, endDim), "start_dim must not come after end_dim");
    return {self.flatten(startDim, endDim)};
}

// ── Ops ───────────────────────────────────────────────────────────────────────

/** @brief Evaluate a lazy expression now: it only holds views, so it must not outlive its operands. */
template <typename Expr>
FloatTensor evaluate(const Expr &expr) {
    FloatTensor out(expr.outputShape());
    out = expr;
    return out;
}

template <typename Op>
auto elementwise(Op operation) {
    return [operation](const FloatTensor &lhs, const FloatTensor &rhs) {
        require(lhs.shape() == rhs.shape(), "shapes must match (no broadcasting), got " + str(lhs.shape()) + " and " + str(rhs.shape()));
        return evaluate(operation(lhs, rhs));
    };
}

FloatTensor pyMatmul(const FloatTensor &input, const FloatTensor &other) {
    requireRank("other", other, 2);
    requireLastDim("input", input, other.shape()[0]);
    return evaluate(matmul(input, other));
}

FloatTensor pyLinear(const FloatTensor &input, const FloatTensor &weight, const FloatTensor *bias) {
    requireRank("weight", weight, 2);
    requireLastDim("input", input, weight.shape()[1]);
    if (bias != nullptr) {
        requireShape("bias", *bias, Shape(weight.shape()[0]));
        return evaluate(linear(input, weight, *bias));
    }
    return evaluate(linear(input, weight));
}

FloatTensor pyRmsNorm(const FloatTensor &input, const FloatTensor &weight, float eps) {
    requireRank("weight", weight, 1);
    requireLastDim("input", input, weight.size());
    return evaluate(rmsNorm(input, weight, eps));
}

FloatTensor pyLayerNorm(const FloatTensor &input, const FloatTensor &weight, const FloatTensor &bias, float eps) {
    requireRank("weight", weight, 1);
    requireShape("bias", bias, weight.shape());
    requireLastDim("input", input, weight.size());
    return evaluate(layerNorm(input, weight, bias, eps));
}

FloatTensor pySoftmax(const FloatTensor &input) {
    requireRank("input", input, 1);
    FloatTensor out(input);
    Ops<CPU, float>::softmax(out.data(), out.size());
    return out;
}

py::tuple pyRope(const FloatTensor &query, const FloatTensor &key, int pos, int headDim, const RopeConfig &config) {
    require(query.shape().numDims() > 0 && key.shape().numDims() > 0, "query and key must have at least one dimension");
    require(pos >= 0, "pos must not be negative");
    require(headDim > 0 && headDim % 2 == 0, "head_dim must be positive and even");
    const auto head_dim = static_cast<size_t>(headDim);
    require(rowSize(query.shape()) % head_dim == 0 && rowSize(key.shape()) % head_dim == 0, "query and key sizes must be multiples of head_dim");
    FloatTensor key_out(key); // the library rotates the key in place
    const FloatTensor frequencies = ropeFrequencies<CPU, float>(head_dim, config);
    FloatTensor query_out = evaluate(rope(query, key_out, pos, frequencies));
    return py::make_tuple(std::move(query_out), std::move(key_out));
}

FloatTensor pyAttention(const FloatTensor &query, const FloatTensor &key, const FloatTensor &value, bool isCausal, bool enableGqa) {
    const size_t rank = query.shape().numDims();
    require(rank == 3 || rank == 4, "query must be (heads, seq, head_dim) or (batch, heads, seq, head_dim), got shape " + str(query.shape()));
    requireRank("key", key, rank);
    const size_t num_heads = query.shape()[rank - 3];
    require(enableGqa || key.shape()[rank - 3] == num_heads, "query and key have different numbers of heads; pass enable_gqa=True for grouped-query attention");
    FloatTensor scratch(Shape((rank == 4 ? query.shape()[0] : 1) * num_heads, key.shape()[rank - 2]));
    return evaluate(scaledDotProductAttention(query, key, value, scratch, isCausal)); // checks everything else
}

// ── Weights ───────────────────────────────────────────────────────────────────

size_t positive(const std::string &name, int value) {
    require(value > 0, name + " must be positive");
    return static_cast<size_t>(value);
}

/** @brief Bind what all layers share, for a wrapper with an m_layer member: load_state_dict, and layer(...) as layer.forward(...). */
template <typename Wrapper, typename Class>
void bindModule(Class &cls) {
    cls.def(
        "load_state_dict",
        [](Wrapper &self, const py::dict &stateDict, bool strict, const std::optional<WeightMapping> &mapping) {
            std::map<std::string, FloatTensor> tensors;
            StateDict<float> views;
            for (const auto &[key, value] : stateDict) {
                const auto name = key.cast<std::string>();
                // Goes through __array__, so NumPy arrays and CPU torch tensors both work.
                const auto array = py::array::ensure(value);
                if (!array) {
                    throw py::type_error("weight '" + name + "' cannot be converted to an array");
                }
                // Weights saved as float16 become float32 without loss.
                const bool is_half = array.dtype().kind() == 'f' && array.itemsize() == 2;
                const FloatTensor &tensor = tensors.emplace(name, tensorFromArray(is_half ? py::array(array.attr("astype")("float32")) : array)).first->second;
                views[name] = tensor.view(tensor.shape());
            }
            return self.m_layer.loadStateDict(views, mapping.value_or(WeightMapping()), strict);
        },
        py::arg("state_dict"), py::arg("strict") = true, py::kw_only(), py::arg("weight_mapping") = py::none(),
        "Copy weights into this layer, as in PyTorch. weight_mapping maps this layer's weight names to the names in state_dict.");
    cls.attr("__call__") = cls.attr("forward");
}

/** @brief Requires positions to be filled in order: skipping ahead would attend to uninitialized cache entries. */
class CachePosition {
 public:
    explicit CachePosition(int seqLen) : m_seq_len(seqLen) { require(seqLen > 0, "seq_len must be positive"); }

    /** @brief Run forward() for `count` positions starting at pos; the position only advances if it succeeds. */
    template <typename Forward>
    FloatTensor advance(int pos, size_t count, Forward forward) {
        requireIndex("pos", pos, static_cast<size_t>(m_seq_len));
        requireIndex("last position", pos + static_cast<int>(count) - 1, static_cast<size_t>(m_seq_len));
        require(pos <= m_filled, "pos " + std::to_string(pos) + " skips ahead; the next unfilled position is " + std::to_string(m_filled));
        FloatTensor result(forward());
        m_filled = pos + static_cast<int>(count);
        return result;
    }

    [[nodiscard]] int filled() const { return m_filled; }

 private:
    int m_seq_len;
    int m_filled = 0;
};

/** @brief Cache for one attention layer. Tracks its own position, since each sequence advances independently. */
struct PyKVCache {
    PyKVCache(int seqLen, int kvDim, int batchSize)
        : position(seqLen), cache(static_cast<size_t>(seqLen), positive("kv_dim", kvDim), positive("batch_size", batchSize)) {}

    /** @brief Check that the cache fits the input x of a layer, and return the number of positions in x. */
    [[nodiscard]] size_t checkInput(const std::string &name, const FloatTensor &x, size_t embedDim, size_t kvDim) const {
        requireLastDim(name, x, embedDim);
        const size_t rank = x.shape().numDims();
        require(rank <= 3, name + " must be (embed_dim,), (seq, embed_dim) or (batch, seq, embed_dim), got shape " + str(x.shape()));
        requireShape("cache", cache.keys, Shape(rank == 3 ? x.shape()[0] : 1, cache.seqLen(), kvDim));
        return rank == 1 ? 1 : x.shape()[rank - 2];
    }

    CachePosition position; // first, so that seqLen is validated before allocating
    KVCache<CPU, float> cache;
};

/** @brief One KVCache per layer of a Transformer, for one sequence. */
struct PyTransformerCache {
    CachePosition position;
    Transformer<CPU, float>::cache_type caches;
};

// ── Layers ────────────────────────────────────────────────────────────────────
// forward() copies its result because the library reuses the output buffer on the next call. DType is the library's: float, or
// a struct like BFloat16Weights.

template <class DType>
class PyLinear {
 public:
    PyLinear(int inFeatures, int outFeatures, bool bias) : m_layer(positive("in_features", inFeatures), positive("out_features", outFeatures), bias) {}

    FloatTensor forward(const FloatTensor &input) {
        requireLastDim("input", input, m_layer.inFeatures());
        return {m_layer.forward(input)};
    }

    [[nodiscard]] FloatTensor weight() const {
        FloatTensor result(m_layer.weight().shape());
        CPU::copy(m_layer.weight().data(), result.data(), result.size());
        return result;
    }

    Linear<CPU, DType> m_layer;
};

template <class DType>
class PyRMSNorm {
 public:
    PyRMSNorm(int normalizedShape, float eps) : m_layer(positive("normalized_shape", normalizedShape), eps) {}

    FloatTensor forward(const FloatTensor &input) {
        requireLastDim("input", input, m_layer.normalizedShape());
        return {m_layer.forward(input)};
    }

    RMSNorm<CPU, DType> m_layer;
};

template <class DType>
class PyLayerNorm {
 public:
    PyLayerNorm(int normalizedShape, float eps) : m_layer(positive("normalized_shape", normalizedShape), eps) {}

    FloatTensor forward(const FloatTensor &input) {
        requireLastDim("input", input, m_layer.normalizedShape());
        return {m_layer.forward(input)};
    }

    LayerNorm<CPU, DType> m_layer;
};

/** @brief Convert an int, or an array or CPU torch tensor of integers, checking that all are in [0, limit). */
Tensor<CPU, int> toTokens(const std::string &name, const py::object &input, size_t limit) {
    const auto array = py::array::ensure(input); // goes through __array__, like the weights
    if (!array || (array.dtype().kind() != 'i' && array.dtype().kind() != 'u')) {
        throw py::type_error(name + " must be integers");
    }
    const auto values = py::array_t<int64_t, py::array::c_style | py::array::forcecast>::ensure(array);
    Tensor<CPU, int> tokens(Shape(std::vector<size_t>(array.shape(), array.shape() + array.ndim())));
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int64_t token = values.data()[i];
        if (token < 0 || static_cast<size_t>(token) >= limit) {
            throw py::index_error("token " + std::to_string(token) + " is out of range [0, " + std::to_string(limit) + ")");
        }
        tokens[i] = static_cast<int>(token);
    }
    return tokens;
}

template <class DType>
class PyEmbedding {
 public:
    PyEmbedding(int numEmbeddings, int embeddingDim) : m_layer(positive("num_embeddings", numEmbeddings), positive("embedding_dim", embeddingDim)) {}

    FloatTensor forward(const py::object &input) { return {m_layer.forward(toTokens("input", input, m_layer.numEmbeddings()))}; }

    Embedding<CPU, DType> m_layer;
};

template <class DType>
class PyFeedForward {
 public:
    PyFeedForward(int embedDim, int hiddenDim) : m_layer(positive("embed_dim", embedDim), positive("hidden_dim", hiddenDim)) {}

    FloatTensor forward(const FloatTensor &input) {
        requireLastDim("input", input, m_layer.embedDim());
        return {m_layer.forward(input)};
    }

    FeedForward<CPU, DType> m_layer;
};

/** @brief Check a head_dim argument, where None and 0 mean embed_dim / num_heads. */
size_t toHeadDim(std::optional<int> headDim) {
    return headDim.value_or(0) == 0 ? 0 : positive("head_dim", *headDim);
}

template <class DType>
class PyMultiheadAttention {
 public:
    PyMultiheadAttention(int embedDim, int numHeads, std::optional<int> numKvHeads, const RopeConfig &rope, std::optional<int> headDim, bool qkNorm,
                         float normEps)
        : m_layer(positive("embed_dim", embedDim), positive("num_heads", numHeads), positive("num_kv_heads", numKvHeads.value_or(numHeads)), rope,
                  toHeadDim(headDim), qkNorm, normEps) {}

    FloatTensor forward(const FloatTensor &query, const FloatTensor &key, const FloatTensor &value, PyKVCache &cache, int pos) {
        const size_t count = cache.checkInput("query", query, m_layer.embedDim(), m_layer.kvDim());
        requireShape("key", key, query.shape());
        requireShape("value", value, query.shape());
        return cache.position.advance(pos, count, [&]() -> const FloatTensor & { return m_layer.forward(query, key, value, cache.cache, pos); });
    }

    [[nodiscard]] size_t kvDim() const { return m_layer.kvDim(); }

    MultiheadAttention<CPU, DType> m_layer;
};

template <class DType>
class PyTransformerBlock {
 public:
    PyTransformerBlock(int embedDim, int numHeads, int numKvHeads, int hiddenDim, const RopeConfig &rope, float normEps, std::optional<int> headDim,
                       bool qkNorm)
        : m_layer(positive("embed_dim", embedDim), positive("num_heads", numHeads), positive("num_kv_heads", numKvHeads), positive("hidden_dim", hiddenDim),
                  rope, normEps, toHeadDim(headDim), qkNorm) {}

    FloatTensor forward(const FloatTensor &input, PyKVCache &cache, int pos) {
        const size_t count = cache.checkInput("input", input, m_layer.embedDim(), m_layer.kvDim());
        return cache.position.advance(pos, count, [&]() -> const FloatTensor & { return m_layer.forward(input, cache.cache, pos); });
    }

    [[nodiscard]] size_t kvDim() const { return m_layer.kvDim(); }

    TransformerBlock<CPU, DType> m_layer;
};

template <class DType>
class PyTransformer {
 public:
    explicit PyTransformer(const TransformerConfig &config) : m_layer(config), m_config(config), m_position(config.seq_len) {}

    [[nodiscard]] PyTransformerCache makeCache(int batchSize) const {
        return {CachePosition(m_config.seq_len), m_layer.makeCache(positive("batch_size", batchSize))};
    }

    /** @brief Takes an int, or integers of shape (seq,) or (batch, seq). Uses the model's own cache when none is given. */
    FloatTensor forward(const py::object &input, int pos, PyTransformerCache *cache) {
        const Tensor<CPU, int> tokens = toTokens("tokens", input, static_cast<size_t>(m_config.vocab_size));
        const size_t rank = tokens.shape().numDims();
        require(rank <= 2 && tokens.size() > 0, "tokens must be an int, or have shape (seq,) or (batch, seq), and not be empty");
        const size_t count = rank == 0 ? 1 : tokens.shape()[rank - 1];
        if (cache == nullptr) {
            return m_position.advance(pos, count, [&]() -> const FloatTensor & { return m_layer.forward(tokens, pos); });
        }
        require(cache->caches.size() == static_cast<size_t>(m_config.num_layers), "cache has a different number of layers than the model");
        const int head_dim = m_config.head_dim > 0 ? m_config.head_dim : m_config.embed_dim / m_config.num_heads;
        const auto kv_dim = static_cast<size_t>(head_dim * m_config.num_kv_heads);
        const size_t batch_size = rank == 2 ? tokens.shape()[0] : 1;
        requireShape("cache", cache->caches.front().keys, Shape(batch_size, static_cast<size_t>(m_config.seq_len), kv_dim));
        return cache->position.advance(pos, count, [&]() -> const FloatTensor & { return m_layer.forward(tokens, pos, cache->caches); });
    }

    [[nodiscard]] TransformerConfig config() const { return m_config; }

    Transformer<CPU, DType> m_layer; // NOLINT(cppcoreguidelines-non-private-member-variables-in-classes): used by bindModule

 private:
    TransformerConfig m_config;
    CachePosition m_position; // for the model's own cache
};

TransformerConfig makeConfig(int embedDim, int hiddenDim, int numLayers, int numHeads, int numKvHeads, int vocabSize, int seqLen, const RopeConfig &rope,
                             float normEps, std::optional<int> headDim, bool qkNorm) {
    for (const int value : {embedDim, hiddenDim, numLayers, numHeads, numKvHeads, vocabSize, seqLen}) {
        require(value > 0, "all TransformerConfig values must be positive");
    }
    requireHeads(embedDim, numHeads, numKvHeads, headDim.value_or(0));
    require(normEps >= 0, "norm_eps must not be negative");
    (void)ropeFrequencies<CPU, float>(2, rope); // checks the settings
    return {.embed_dim = embedDim,
            .hidden_dim = hiddenDim,
            .num_layers = numLayers,
            .num_heads = numHeads,
            .num_kv_heads = numKvHeads,
            .vocab_size = vocabSize,
            .seq_len = seqLen,
            .rope = rope,
            .norm_eps = normEps,
            .head_dim = headDim.value_or(0),
            .qk_norm = qkNorm};
}

/** @brief Add the classes for all layers with weights of one type to a module. */
template <class DType>
void bindLayers(py::module_ &m) {
    // Constructors take sizes and initialize random weights; load_state_dict replaces them.
    py::class_<PyLinear<DType>> linearClass(m, "Linear", "Linear layer. Unlike in PyTorch, bias is off by default.");
    linearClass.def(py::init<int, int, bool>(), py::arg("in_features"), py::arg("out_features"), py::arg("bias") = false)
        .def_property_readonly("weight", &PyLinear<DType>::weight, "A copy of the weight (out_features, in_features).")
        .def("forward", &PyLinear<DType>::forward, py::arg("input"));
    bindModule<PyLinear<DType>>(linearClass);

    py::class_<PyRMSNorm<DType>> pyRMSNorm(m, "RMSNorm", "RMS normalization of the last dimension.");
    pyRMSNorm.def(py::init<int, float>(), py::arg("normalized_shape"), py::arg("eps") = 1e-5F).def("forward", &PyRMSNorm<DType>::forward, py::arg("input"));
    bindModule<PyRMSNorm<DType>>(pyRMSNorm);

    py::class_<PyLayerNorm<DType>> pyLayerNorm(m, "LayerNorm", "Layer normalization of the last dimension.");
    pyLayerNorm.def(py::init<int, float>(), py::arg("normalized_shape"), py::arg("eps") = 1e-5F).def("forward", &PyLayerNorm<DType>::forward, py::arg("input"));
    bindModule<PyLayerNorm<DType>>(pyLayerNorm);

    py::class_<PyEmbedding<DType>> pyEmbedding(m, "Embedding", "Lookup table with one vector per token.");
    pyEmbedding.def(py::init<int, int>(), py::arg("num_embeddings"), py::arg("embedding_dim"))
        .def("forward", &PyEmbedding<DType>::forward, py::arg("input"), "Return the vectors (..., embedding_dim) of integers of any shape.");
    bindModule<PyEmbedding<DType>>(pyEmbedding);

    py::class_<PyFeedForward<DType>> pyFeedForward(m, "FeedForward");
    pyFeedForward.def(py::init<int, int>(), py::arg("embed_dim"), py::arg("hidden_dim")).def("forward", &PyFeedForward<DType>::forward, py::arg("input"));
    bindModule<PyFeedForward<DType>>(pyFeedForward);

    py::class_<PyMultiheadAttention<DType>> pyMultiheadAttention(m, "MultiheadAttention", "Multi-head self-attention with RoPE and a KV cache.");
    pyMultiheadAttention
        .def(py::init<int, int, std::optional<int>, const RopeConfig &, std::optional<int>, bool, float>(), py::arg("embed_dim"), py::arg("num_heads"),
             py::arg("num_kv_heads") = py::none(), py::arg("rope") = RopeConfig{}, py::arg("head_dim") = py::none(), py::arg("qk_norm") = false,
             py::arg("norm_eps") = 1e-5F)
        .def_property_readonly("kv_dim", &PyMultiheadAttention<DType>::kvDim, "Key/value width, for creating a KVCache.")
        .def("forward", &PyMultiheadAttention<DType>::forward, py::arg("query"), py::arg("key"), py::arg("value"), py::arg("cache"), py::arg("pos"),
             "Causal attention for (embed_dim,), (seq, embed_dim) or (batch, seq, embed_dim) starting at position pos. For self-attention, pass the same "
             "tensor three times.");
    bindModule<PyMultiheadAttention<DType>>(pyMultiheadAttention);

    py::class_<PyTransformerBlock<DType>> pyTransformerBlock(m, "TransformerBlock");
    pyTransformerBlock
        .def(py::init<int, int, int, int, const RopeConfig &, float, std::optional<int>, bool>(), py::arg("embed_dim"), py::arg("num_heads"),
             py::arg("num_kv_heads"), py::arg("hidden_dim"), py::arg("rope") = RopeConfig{}, py::arg("norm_eps") = 1e-5F, py::arg("head_dim") = py::none(),
             py::arg("qk_norm") = false)
        .def_property_readonly("kv_dim", &PyTransformerBlock<DType>::kvDim, "Key/value width, for creating a KVCache.")
        .def("forward", &PyTransformerBlock<DType>::forward, py::arg("input"), py::arg("cache"), py::arg("pos"));
    bindModule<PyTransformerBlock<DType>>(pyTransformerBlock);

    py::class_<PyTransformer<DType>> pyTransformer(m, "Transformer");
    pyTransformer.def(py::init<const TransformerConfig &>(), py::arg("config"))
        .def_property_readonly("config", &PyTransformer<DType>::config)
        .def("make_cache", &PyTransformer<DType>::makeCache, py::arg("batch_size") = 1, "Return an empty cache for one sequence or a batch of them.")
        .def("forward", &PyTransformer<DType>::forward, py::arg("tokens"), py::arg("pos"), py::arg("cache") = py::none(),
             "Return the logits (..., vocab_size) for an int, (seq,) or (batch, seq) tokens. Without a cache, uses one owned by the model.");
    bindModule<PyTransformer<DType>>(pyTransformer);
}

} // namespace

PYBIND11_MODULE(transformers_lite, m) {
    m.doc() = "Python bindings for transformers-lite, intended for testing against NumPy and PyTorch.";
    m.attr("has_avx2") = kCPUAccelerator == CPUAccelerator::AVX2;
    m.attr("has_avx512") = kCPUAccelerator == CPUAccelerator::AVX512;
    m.attr("has_neon") = kCPUAccelerator == CPUAccelerator::NEON;

    py::class_<FloatTensor>(m, "Tensor", "A float32 CPU tensor. transpose, narrow, view, flatten and unflatten return tensors that share memory.")
        .def(py::init(&tensorFromArray), py::arg("array"), "Copy a float32 NumPy array.")
        .def_property_readonly("shape", &shapeTuple)
        .def_property_readonly("ndim", [](const FloatTensor &self) { return self.shape().numDims(); })
        .def_property_readonly("size", [](const FloatTensor &self) { return self.size(); })
        .def("transpose", &pyTranspose, py::arg("dim0"), py::arg("dim1"), py::keep_alive<0, 1>(), "Return a view with two dimensions swapped.")
        .def("narrow", &pyNarrow, py::arg("dim"), py::arg("start"), py::arg("length"), py::keep_alive<0, 1>(),
             "Return a view of entries start .. start + length - 1 of one dimension.")
        .def("view", &pyView, py::keep_alive<0, 1>(), "Return a view with another shape, e.g. view(2, 3). The tensor must be contiguous.")
        .def("unflatten", &pyUnflatten, py::arg("dim"), py::arg("sizes"), py::keep_alive<0, 1>(), "Return a view with one dimension split into several.")
        .def("flatten", &pyFlatten, py::arg("start_dim") = 0, py::arg("end_dim") = -1, py::keep_alive<0, 1>(),
             "Return a view with several dimensions joined. Unlike PyTorch, never copies: they must be contiguous.")
        .def("is_contiguous", [](const FloatTensor &self) { return self.isContiguous(); })
        .def(
            "contiguous", [](const FloatTensor &self) { return self.contiguous(); }, "Return a packed copy. Unlike PyTorch, always copies.")
        .def("numpy", &arrayView, "Return a writable array that shares this tensor's memory.")
        .def(
            "copy", [](const FloatTensor &self) { return FloatTensor(self); }, "Return an independent copy.")
        .def(
            "clone", [](const FloatTensor &self) { return FloatTensor(self); }, "Return an independent copy; same as copy(), named as in PyTorch.")
        .def(
            "numel", [](const FloatTensor &self) { return self.numElements(); }, "Return the number of elements; same as size, named as in PyTorch.")
        .def("__add__", elementwise([](const auto &lhs, const auto &rhs) { return lhs + rhs; }), py::is_operator())
        .def("__sub__", elementwise([](const auto &lhs, const auto &rhs) { return lhs - rhs; }), py::is_operator())
        .def("__mul__", elementwise([](const auto &lhs, const auto &rhs) { return lhs * rhs; }), py::is_operator())
        .def("__truediv__", elementwise([](const auto &lhs, const auto &rhs) { return lhs / rhs; }), py::is_operator())
        .def("__repr__", [](const FloatTensor &self) { return "Tensor(shape=" + str(self.shape()) + ", dtype=float32)"; });

    m.def("matmul", &pyMatmul, py::arg("input"), py::arg("other"), "Matrix product of input (..., n) and other (n, m), as torch.matmul.");
    m.def("linear", &pyLinear, py::arg("input"), py::arg("weight"), py::arg("bias") = py::none(), "input (..., in_features) @ weight.T + bias, as F.linear.");
    m.def("rms_norm", &pyRmsNorm, py::arg("input"), py::arg("weight"), py::arg("eps") = 1e-5F, "RMS normalization of the last dimension.");
    m.def("layer_norm", &pyLayerNorm, py::arg("input"), py::arg("weight"), py::arg("bias"), py::arg("eps") = 1e-5F,
          "Layer normalization of the last dimension.");
    m.def("silu", [](const FloatTensor &input) { return evaluate(silu(input)); }, py::arg("input"));
    m.def("softmax", &pySoftmax, py::arg("input"));
    // before the functions and layers that have a RopeConfig as default argument
    py::class_<RopeScaling>(m, "RopeScaling", R"(Llama 3.1's change to the RoPE frequencies, "rope_type": "llama3" in Hugging Face configs.)")
        .def(py::init([](float factor, float lowFreqFactor, float highFreqFactor, float originalSeqLen) {
                 return RopeScaling{.factor = factor, .low_freq_factor = lowFreqFactor, .high_freq_factor = highFreqFactor, .original_seq_len = originalSeqLen};
             }),
             py::kw_only(), py::arg("factor"), py::arg("low_freq_factor"), py::arg("high_freq_factor"), py::arg("original_seq_len"))
        .def_readonly("factor", &RopeScaling::factor)
        .def_readonly("low_freq_factor", &RopeScaling::low_freq_factor)
        .def_readonly("high_freq_factor", &RopeScaling::high_freq_factor)
        .def_readonly("original_seq_len", &RopeScaling::original_seq_len);
    py::class_<RopeConfig>(m, "RopeConfig", "Settings of the rotary position embedding. The defaults are those of Llama 2.")
        .def(py::init([](float theta, const std::optional<RopeScaling> &scaling) { return RopeConfig{.theta = theta, .scaling = scaling}; }), py::kw_only(),
             py::arg("theta") = 10000.0F, py::arg("scaling") = py::none())
        .def_readonly("theta", &RopeConfig::theta)
        .def_readonly("scaling", &RopeConfig::scaling)
        .def("__repr__", [](const RopeConfig &self) {
            return "RopeConfig(theta=" + std::to_string(self.theta) + (self.scaling ? ", scaling=RopeScaling(...)" : "") + ")";
        });

    m.def("rope", &pyRope, py::arg("query"), py::arg("key"), py::arg("pos"), py::arg("head_dim"), py::arg("config") = RopeConfig{},
          "Return rotated copies of (query, key), each (embed_dim,) or (..., seq, embed_dim) starting at position pos.");
    m.def("scaled_dot_product_attention", &pyAttention, py::arg("query"), py::arg("key"), py::arg("value"), py::kw_only(), py::arg("is_causal") = false,
          py::arg("enable_gqa") = false, "Attention over ([batch,] heads, seq, head_dim) tensors, as in PyTorch. Rows must be contiguous.");

    py::class_<LoadResult>(m, "LoadResult", "Weights that load_state_dict could not match up; empty unless strict=False.")
        .def_readonly("missing_keys", &LoadResult::missing_keys)
        .def_readonly("unexpected_keys", &LoadResult::unexpected_keys);

    m.def("manual_seed", &manualSeed, py::arg("seed"), "Seed random weight initialization. The values differ from PyTorch's.");

    py::class_<PyKVCache>(m, "KVCache", "Keys and values of a sequence, or a batch of them, for one MultiheadAttention or TransformerBlock.")
        .def(py::init<int, int, int>(), py::arg("seq_len"), py::arg("kv_dim"), py::arg("batch_size") = 1)
        .def_property_readonly(
            "length", [](const PyKVCache &self) { return self.position.filled(); }, "Number of positions filled.")
        .def("copy", [](const PyKVCache &self) { return PyKVCache(self); }, "Return an independent copy, to branch the sequence.");

    py::class_<PyTransformerCache>(m, "TransformerCache",
                                   "Keys and values of a sequence, or a batch of them, for a whole Transformer; see Transformer.make_cache().")
        .def_property_readonly(
            "length", [](const PyTransformerCache &self) { return self.position.filled(); }, "Number of positions filled.")
        .def("copy", [](const PyTransformerCache &self) { return PyTransformerCache(self); }, "Return an independent copy, to branch the sequence.");

    py::class_<TransformerConfig>(m, "TransformerConfig")
        .def(py::init(&makeConfig), py::kw_only(), py::arg("embed_dim"), py::arg("hidden_dim"), py::arg("num_layers"), py::arg("num_heads"),
             py::arg("num_kv_heads"), py::arg("vocab_size"), py::arg("seq_len"), py::arg("rope") = RopeConfig{}, py::arg("norm_eps") = 1e-5F,
             py::arg("head_dim") = py::none(), py::arg("qk_norm") = false)
        .def_readonly("embed_dim", &TransformerConfig::embed_dim)
        .def_readonly("hidden_dim", &TransformerConfig::hidden_dim)
        .def_readonly("num_layers", &TransformerConfig::num_layers)
        .def_readonly("num_heads", &TransformerConfig::num_heads)
        .def_readonly("num_kv_heads", &TransformerConfig::num_kv_heads)
        .def_readonly("vocab_size", &TransformerConfig::vocab_size)
        .def_readonly("seq_len", &TransformerConfig::seq_len)
        .def_readonly("rope", &TransformerConfig::rope)
        .def_readonly("norm_eps", &TransformerConfig::norm_eps)
        .def_readonly("head_dim", &TransformerConfig::head_dim, "Size of each head; 0 means embed_dim / num_heads.")
        .def_readonly("qk_norm", &TransformerConfig::qk_norm);

    // The layers are in this module with float32 weights, and in a submodule for each other weight type.
    bindLayers<float>(m);
    py::module_ bfloat16_weights = m.def_submodule("bfloat16_weights", "The layers with weights stored as bfloat16. They calculate in float32.");
    bindLayers<BFloat16Weights>(bfloat16_weights);
    py::module_ float16_weights = m.def_submodule("float16_weights", "The layers with weights stored as float16. They calculate in float32.");
    bindLayers<Float16Weights>(float16_weights);
}
