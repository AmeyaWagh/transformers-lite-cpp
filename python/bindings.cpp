#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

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
    tensor.copyFrom(const_cast<float *>(contiguous.data()), tensor.size());
    return tensor;
}

py::tuple shapeTuple(const FloatTensor &tensor) {
    return py::tuple(py::cast(tensor.shape().shapeVec()));
}

/** @brief Wrap the tensor's memory in an array; `owner` keeps the tensor alive as long as the array. */
py::array_t<float> arrayView(const py::object &owner) {
    auto &tensor = owner.cast<FloatTensor &>();
    std::vector<py::ssize_t> strides; // NumPy counts bytes
    for (const size_t stride : tensor.shape().strideVec()) {
        strides.push_back(static_cast<py::ssize_t>(stride * sizeof(float)));
    }
    return py::array_t<float>(tensor.shape().shapeVec(), std::move(strides), tensor.data(), owner);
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

void requireIndex(const std::string &name, int index, size_t size) {
    if (index < 0 || static_cast<size_t>(index) >= size) {
        throw py::index_error(name + " " + std::to_string(index) + " is out of range [0, " + std::to_string(size) + ")");
    }
}

void requireHeads(int dim, int nHeads, int nKvHeads) {
    require(nHeads > 0 && nKvHeads > 0, "n_heads and n_kv_heads must be positive");
    require(dim % nHeads == 0, "dim must be divisible by n_heads");
    require(nHeads % nKvHeads == 0, "n_heads must be divisible by n_kv_heads");
    require((dim / nHeads) % 2 == 0, "head size (dim / n_heads) must be even for RoPE");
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
    return FloatTensor(self.transpose(checkedDim(self, dim0), checkedDim(self, dim1)));
}

FloatTensor pyNarrow(const FloatTensor &self, int dim, int start, int length) {
    const size_t axis = checkedDim(self, dim);
    require(start >= 0, "start must not be negative");
    require(length > 0, "length must be positive: empty tensors are not supported");
    return FloatTensor(self.narrow(axis, static_cast<size_t>(start), static_cast<size_t>(length)));
}

FloatTensor pyView(const FloatTensor &self, const py::args &dims) {
    std::vector<size_t> shape;
    for (const auto &dim : dims) {
        const int size = dim.cast<int>();
        require(size > 0, "view dimensions must be positive");
        shape.push_back(static_cast<size_t>(size));
    }
    return FloatTensor(self.view(Shape(shape)));
}

// ── Ops ───────────────────────────────────────────────────────────────────────

/** @brief Evaluate a lazy expression now: it only holds views, so it must not outlive its operands. */
template <typename Expr> FloatTensor evaluate(const Expr &expr) {
    FloatTensor out(expr.outputShape());
    out = expr;
    return out;
}

template <typename Op> auto elementwise(Op operation) {
    return [operation](const FloatTensor &lhs, const FloatTensor &rhs) {
        require(lhs.shape() == rhs.shape(), "shapes must match (no broadcasting), got " + str(lhs.shape()) + " and " + str(rhs.shape()));
        return evaluate(operation(lhs, rhs));
    };
}

FloatTensor pyMatmul(const FloatTensor &x, const FloatTensor &weight) {
    requireRank("x", x, 1);
    requireRank("weight", weight, 2);
    require(weight.shape()[1] == x.size(), "weight " + str(weight.shape()) + " and x " + str(x.shape()) + " are incompatible");
    return evaluate(matmul(x, weight));
}

FloatTensor pyRmsNorm(const FloatTensor &x, const FloatTensor &weight) {
    requireRank("x", x, 1);
    requireShape("weight", weight, x.shape());
    return evaluate(rmsNorm(x, weight));
}

FloatTensor pySoftmax(const FloatTensor &x) {
    requireRank("x", x, 1);
    FloatTensor out(x);
    Ops<CPU, float>::softmax(out.data(), out.size());
    return out;
}

py::tuple pyRope(const FloatTensor &query, const FloatTensor &key, int pos, int headSize) {
    requireRank("query", query, 1);
    requireRank("key", key, 1);
    require(pos >= 0, "pos must not be negative");
    require(headSize > 0 && headSize % 2 == 0, "head_size must be positive and even");
    const auto head_size = static_cast<size_t>(headSize);
    require(query.size() % head_size == 0 && key.size() % head_size == 0, "query and key sizes must be multiples of head_size");
    require(key.size() <= query.size(), "key must not be larger than query");
    FloatTensor key_out(key); // the library rotates the key in place
    FloatTensor query_out = evaluate(rope(query, key_out, pos, head_size));
    return py::make_tuple(std::move(query_out), std::move(key_out));
}

FloatTensor pyAttention(const FloatTensor &query, const FloatTensor &key, const FloatTensor &value, bool isCausal, bool enableGqa) {
    requireRank("query", query, 3);
    requireRank("key", key, 3);
    const size_t n_heads = query.shape()[0];
    require(enableGqa || key.shape()[0] == n_heads, "query and key have different numbers of heads; pass enable_gqa=True for grouped-query attention");
    FloatTensor scratch(Shape(n_heads, key.shape()[1]));
    return evaluate(scaledDotProductAttention(query, key, value, scratch, isCausal)); // checks everything else
}

// ── Weights ───────────────────────────────────────────────────────────────────

/** @brief Owns copies of a Python state dict's weights. Layers only borrow, so each layer wrapper stores one of these. */
class Weights {
 public:
    explicit Weights(const py::dict &stateDict) {
        for (const auto &[key, value] : stateDict) {
            const auto name = key.cast<std::string>();
            // Goes through __array__, so NumPy arrays and CPU torch tensors both work.
            const auto array = py::array::ensure(value);
            if (!array) {
                throw py::type_error("weight '" + name + "' cannot be converted to an array");
            }
            m_tensors.emplace(name, tensorFromArray(array));
        }
    }

    [[nodiscard]] const FloatTensor &at(const std::string &name) const {
        const auto found = m_tensors.find(name);
        if (found == m_tensors.end()) {
            throw py::key_error("missing weight '" + name + "'");
        }
        return found->second;
    }

    /** @brief Size of one dimension of a weight matrix, used to infer layer dimensions. */
    [[nodiscard]] size_t matrixDim(const std::string &name, size_t axis) const {
        requireRank(name, at(name), 2);
        return at(name).shape()[axis];
    }

    /** @brief Require exactly these weights with these shapes. */
    void check(const std::map<std::string, Shape> &expected) const {
        for (const auto &[name, shape] : expected) {
            requireShape(name, at(name), shape);
        }
        for (const auto &[name, tensor] : m_tensors) {
            require(expected.contains(name), "unexpected weight '" + name + "'");
        }
    }

    [[nodiscard]] StateDict<float> views() const {
        StateDict<float> result;
        for (const auto &[name, tensor] : m_tensors) {
            result[name] = tensor;
        }
        return result;
    }

 private:
    std::map<std::string, FloatTensor> m_tensors;
};

std::map<std::string, Shape> blockShapes(const std::string &prefix, size_t dim, size_t kvDim, size_t hiddenDim) {
    return {
        {prefix + "attention.wq.weight", Shape(dim, dim)},
        {prefix + "attention.wk.weight", Shape(kvDim, dim)},
        {prefix + "attention.wv.weight", Shape(kvDim, dim)},
        {prefix + "attention.wo.weight", Shape(dim, dim)},
        {prefix + "attention_norm.weight", Shape(dim)},
        {prefix + "ffn_norm.weight", Shape(dim)},
        {prefix + "feedforward.w1.weight", Shape(hiddenDim, dim)},
        {prefix + "feedforward.w2.weight", Shape(dim, hiddenDim)},
        {prefix + "feedforward.w3.weight", Shape(hiddenDim, dim)},
    };
}

/** @brief Requires positions to be filled in order: skipping ahead would attend to uninitialized cache entries. */
class CachePosition {
 public:
    explicit CachePosition(int seqLen) : m_seq_len(seqLen) { require(seqLen > 0, "seq_len must be positive"); }

    void advanceTo(int pos) {
        requireIndex("pos", pos, static_cast<size_t>(m_seq_len));
        require(pos <= m_filled, "pos " + std::to_string(pos) + " skips ahead; the next unfilled position is " + std::to_string(m_filled));
        m_filled = pos + 1;
    }

    [[nodiscard]] int filled() const { return m_filled; }

 private:
    int m_seq_len;
    int m_filled = 0;
};

/** @brief Cache for one attention layer. Tracks its own position, since each sequence advances independently. */
struct PyKVCache {
    PyKVCache(int seqLen, int kvDim) : position(seqLen), cache(static_cast<size_t>(seqLen), checkedDim(kvDim)) {}

    void requireFor(size_t seqLen, size_t kvDim) const { requireShape("cache", cache.keys, Shape(seqLen, kvDim)); }

    CachePosition position; // first, so that seqLen is validated before allocating
    KVCache<CPU, float> cache;

 private:
    static size_t checkedDim(int kvDim) {
        require(kvDim > 0, "kv_dim must be positive");
        return static_cast<size_t>(kvDim);
    }
};

/** @brief One KVCache per layer of a Transformer, for one sequence. */
struct PyTransformerCache {
    CachePosition position;
    Transformer<CPU, float>::cache_type caches;
};

// ── Layers ────────────────────────────────────────────────────────────────────
// forward() copies its result because the library reuses the output buffer on the next call.

class PyLinear {
 public:
    explicit PyLinear(const py::dict &stateDict) : m_weights(stateDict), m_in_dim(m_weights.matrixDim("weight", 1)) {
        m_weights.check({{"weight", Shape(m_weights.matrixDim("weight", 0), m_in_dim)}});
        m_layer.initializeLayer(m_weights.views());
    }

    FloatTensor forward(const FloatTensor &x) {
        requireShape("x", x, Shape(m_in_dim));
        return {m_layer.forward(x)};
    }

 private:
    Weights m_weights;
    size_t m_in_dim;
    Linear<CPU, float> m_layer;
};

class PyFeedForward {
 public:
    explicit PyFeedForward(const py::dict &stateDict)
        : m_weights(stateDict), m_hidden_dim(m_weights.matrixDim("w1.weight", 0)), m_dim(m_weights.matrixDim("w1.weight", 1)), m_layer(m_dim, m_hidden_dim) {
        m_weights.check({{"w1.weight", Shape(m_hidden_dim, m_dim)}, {"w2.weight", Shape(m_dim, m_hidden_dim)}, {"w3.weight", Shape(m_hidden_dim, m_dim)}});
        m_layer.initializeLayer(m_weights.views());
    }

    FloatTensor forward(const FloatTensor &x) {
        requireShape("x", x, Shape(m_dim));
        return {m_layer.forward(x)};
    }

 private:
    Weights m_weights;
    size_t m_hidden_dim;
    size_t m_dim;
    FeedForward<CPU, float> m_layer;
};

/** @brief Key/value width per position, after validating the head configuration. */
size_t checkedKvDim(size_t dim, int nHeads, int nKvHeads) {
    requireHeads(static_cast<int>(dim), nHeads, nKvHeads);
    return dim / static_cast<size_t>(nHeads) * static_cast<size_t>(nKvHeads);
}

size_t checkedSeqLen(int seqLen) {
    require(seqLen > 0, "seq_len must be positive");
    return static_cast<size_t>(seqLen);
}

class PyAttention {
 public:
    PyAttention(const py::dict &stateDict, int nHeads, int nKvHeads, int seqLen)
        : m_weights(stateDict), m_seq_len(checkedSeqLen(seqLen)), m_dim(m_weights.matrixDim("wq.weight", 1)), m_kv_dim(checkedKvDim(m_dim, nHeads, nKvHeads)),
          m_layer(m_kv_dim, m_dim, static_cast<size_t>(nHeads), static_cast<size_t>(nKvHeads), static_cast<size_t>(seqLen)) {
        m_weights.check({{"wq.weight", Shape(m_dim, m_dim)}, {"wk.weight", Shape(m_kv_dim, m_dim)}, {"wv.weight", Shape(m_kv_dim, m_dim)}});
        m_layer.initializeLayer(m_weights.views());
    }

    FloatTensor forward(const FloatTensor &x, PyKVCache &cache, int pos) {
        requireShape("x", x, Shape(m_dim));
        cache.requireFor(m_seq_len, m_kv_dim);
        cache.position.advanceTo(pos);
        return {m_layer.forward(x, cache.cache, pos)};
    }

 private:
    Weights m_weights;
    size_t m_seq_len;
    size_t m_dim;
    size_t m_kv_dim;
    Attention<CPU, float> m_layer;
};

class PyTransformerBlock {
 public:
    PyTransformerBlock(const py::dict &stateDict, int nHeads, int nKvHeads, int seqLen)
        : m_weights(stateDict), m_seq_len(checkedSeqLen(seqLen)), m_dim(m_weights.matrixDim("attention.wq.weight", 1)),
          m_kv_dim(checkedKvDim(m_dim, nHeads, nKvHeads)), m_hidden_dim(m_weights.matrixDim("feedforward.w1.weight", 0)),
          m_layer(m_kv_dim, m_dim, static_cast<size_t>(nHeads), static_cast<size_t>(nKvHeads), static_cast<size_t>(seqLen), m_hidden_dim) {
        m_weights.check(blockShapes("", m_dim, m_kv_dim, m_hidden_dim));
        m_layer.initializeLayer(m_weights.views());
    }

    FloatTensor forward(const FloatTensor &x, PyKVCache &cache, int pos) {
        requireShape("x", x, Shape(m_dim));
        cache.requireFor(m_seq_len, m_kv_dim);
        cache.position.advanceTo(pos);
        return {m_layer.forward(x, cache.cache, pos)};
    }

 private:
    Weights m_weights;
    size_t m_seq_len;
    size_t m_dim;
    size_t m_kv_dim;
    size_t m_hidden_dim;
    TransformerBlock<CPU, float> m_layer;
};

class PyTransformer {
 public:
    PyTransformer(TransformerConfig config, const py::dict &stateDict) : m_config(config), m_weights(stateDict), m_position(config.seq_len) {
        const auto dim = static_cast<size_t>(config.dim);
        const auto vocab_size = static_cast<size_t>(config.vocab_size);
        const size_t kv_dim = checkedKvDim(dim, config.n_heads, config.n_kv_heads);
        std::map<std::string, Shape> expected{
            {"token_embedding_table.weight", Shape(vocab_size, dim)}, {"rms_final.weight", Shape(dim)}, {"output.weight", Shape(vocab_size, dim)}};
        for (int i = 0; i < config.n_layers; ++i) {
            expected.merge(blockShapes("layers." + std::to_string(i) + ".", dim, kv_dim, static_cast<size_t>(config.hidden_dim)));
        }
        m_weights.check(expected);
        m_model = std::make_unique<Transformer<CPU, float>>(m_config, m_weights.views());
    }

    [[nodiscard]] PyTransformerCache makeCache() const { return {CachePosition(m_config.seq_len), m_model->makeCache()}; }

    /** @brief Uses the model's own cache when none is given. */
    FloatTensor forward(int token, int pos, PyTransformerCache *cache) {
        requireIndex("token", token, static_cast<size_t>(m_config.vocab_size));
        if (cache == nullptr) {
            m_position.advanceTo(pos);
            return {m_model->forward(token, pos)};
        }
        require(cache->caches.size() == static_cast<size_t>(m_config.n_layers), "cache has a different number of layers than the model");
        const size_t kv_dim = checkedKvDim(static_cast<size_t>(m_config.dim), m_config.n_heads, m_config.n_kv_heads);
        requireShape("cache", cache->caches.front().keys, Shape(static_cast<size_t>(m_config.seq_len), kv_dim));
        cache->position.advanceTo(pos);
        return {m_model->forward(token, pos, cache->caches)};
    }

    [[nodiscard]] TransformerConfig config() const { return m_config; }

 private:
    TransformerConfig m_config;
    Weights m_weights;
    CachePosition m_position;                         // for the model's own cache
    std::unique_ptr<Transformer<CPU, float>> m_model; // built only after the weights are validated
};

TransformerConfig makeConfig(int dim, int hiddenDim, int nLayers, int nHeads, int nKvHeads, int vocabSize, int seqLen) {
    for (const int value : {dim, hiddenDim, nLayers, nHeads, nKvHeads, vocabSize, seqLen}) {
        require(value > 0, "all TransformerConfig values must be positive");
    }
    requireHeads(dim, nHeads, nKvHeads);
    return {dim, hiddenDim, nLayers, nHeads, nKvHeads, vocabSize, seqLen};
}

} // namespace

PYBIND11_MODULE(transformers_lite, m) {
    m.doc() = "Python bindings for transformers-lite, intended for testing against NumPy and PyTorch.";
    m.attr("has_avx512") = kCPUAccelerator == CPUAccelerator::AVX512;

    py::class_<FloatTensor>(m, "Tensor", "A float32 CPU tensor. transpose, narrow and view return tensors that share memory.")
        .def(py::init(&tensorFromArray), py::arg("array"), "Copy a float32 NumPy array.")
        .def_property_readonly("shape", &shapeTuple)
        .def_property_readonly("ndim", [](const FloatTensor &self) { return self.shape().numDims(); })
        .def_property_readonly("size", [](const FloatTensor &self) { return self.size(); })
        .def("transpose", &pyTranspose, py::arg("dim0"), py::arg("dim1"), py::keep_alive<0, 1>(), "Return a view with two dimensions swapped.")
        .def("narrow", &pyNarrow, py::arg("dim"), py::arg("start"), py::arg("length"), py::keep_alive<0, 1>(),
             "Return a view of entries start .. start + length - 1 of one dimension.")
        .def("view", &pyView, py::keep_alive<0, 1>(), "Return a view with another shape, e.g. view(2, 3). The tensor must be contiguous.")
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

    m.def("matmul", &pyMatmul, py::arg("x"), py::arg("weight"), "weight (m, n) times x (n,).");
    m.def("rms_norm", &pyRmsNorm, py::arg("x"), py::arg("weight"), "RMS normalization with eps=1e-5.");
    m.def("silu", [](const FloatTensor &x) { return evaluate(silu(x)); }, py::arg("x"));
    m.def("softmax", &pySoftmax, py::arg("x"));
    m.def("rope", &pyRope, py::arg("query"), py::arg("key"), py::arg("pos"), py::arg("head_size"), "Return rotated copies of (query, key).");
    m.def("scaled_dot_product_attention", &pyAttention, py::arg("query"), py::arg("key"), py::arg("value"), py::kw_only(), py::arg("is_causal") = false,
          py::arg("enable_gqa") = false, "Attention over (heads, seq, head_size) tensors, as in PyTorch. Rows must be contiguous.");

    py::class_<PyLinear>(m, "Linear").def(py::init<const py::dict &>(), py::arg("state_dict")).def("forward", &PyLinear::forward, py::arg("x"));

    py::class_<PyFeedForward>(m, "FeedForward").def(py::init<const py::dict &>(), py::arg("state_dict")).def("forward", &PyFeedForward::forward, py::arg("x"));

    py::class_<PyKVCache>(m, "KVCache", "Keys and values of one sequence for one Attention or TransformerBlock.")
        .def(py::init<int, int>(), py::arg("seq_len"), py::arg("kv_dim"))
        .def_property_readonly(
            "length", [](const PyKVCache &self) { return self.position.filled(); }, "Number of positions filled.")
        .def("copy", [](const PyKVCache &self) { return PyKVCache(self); }, "Return an independent copy, to branch the sequence.");

    py::class_<PyTransformerCache>(m, "TransformerCache", "Keys and values of one sequence for a whole Transformer; see Transformer.make_cache().")
        .def_property_readonly(
            "length", [](const PyTransformerCache &self) { return self.position.filled(); }, "Number of positions filled.")
        .def("copy", [](const PyTransformerCache &self) { return PyTransformerCache(self); }, "Return an independent copy, to branch the sequence.");

    py::class_<PyAttention>(m, "Attention", "Attention without the output projection, which TransformerBlock applies.")
        .def(py::init<const py::dict &, int, int, int>(), py::arg("state_dict"), py::arg("n_heads"), py::arg("n_kv_heads"), py::arg("seq_len"))
        .def("forward", &PyAttention::forward, py::arg("x"), py::arg("cache"), py::arg("pos"));

    py::class_<PyTransformerBlock>(m, "TransformerBlock")
        .def(py::init<const py::dict &, int, int, int>(), py::arg("state_dict"), py::arg("n_heads"), py::arg("n_kv_heads"), py::arg("seq_len"))
        .def("forward", &PyTransformerBlock::forward, py::arg("x"), py::arg("cache"), py::arg("pos"));

    py::class_<TransformerConfig>(m, "TransformerConfig")
        .def(py::init(&makeConfig), py::kw_only(), py::arg("dim"), py::arg("hidden_dim"), py::arg("n_layers"), py::arg("n_heads"), py::arg("n_kv_heads"),
             py::arg("vocab_size"), py::arg("seq_len"))
        .def_readonly("dim", &TransformerConfig::dim)
        .def_readonly("hidden_dim", &TransformerConfig::hidden_dim)
        .def_readonly("n_layers", &TransformerConfig::n_layers)
        .def_readonly("n_heads", &TransformerConfig::n_heads)
        .def_readonly("n_kv_heads", &TransformerConfig::n_kv_heads)
        .def_readonly("vocab_size", &TransformerConfig::vocab_size)
        .def_readonly("seq_len", &TransformerConfig::seq_len);

    py::class_<PyTransformer>(m, "Transformer")
        .def(py::init<TransformerConfig, const py::dict &>(), py::arg("config"), py::arg("state_dict"))
        .def_property_readonly("config", &PyTransformer::config)
        .def("make_cache", &PyTransformer::makeCache, "Return an empty cache for one sequence.")
        .def("forward", &PyTransformer::forward, py::arg("token"), py::arg("pos"), py::arg("cache") = py::none(),
             "Return the logits (vocab_size,) for one token. Without a cache, uses one owned by the model.");
}
