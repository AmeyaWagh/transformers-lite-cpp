#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "memory.hpp"

namespace transformers_lite {

class Shape;

/** @brief Stream insertion operator for Shape (forward declaration). */
std::ostream &operator<<(std::ostream &os, const Shape &shape);

/**
 * @brief Dimensions and strides of a tensor. Strides are in elements, not bytes.
 *
 */
class Shape {
 public:
    /** @brief Largest supported number of dimensions. Storage is inline, so copying a Shape never allocates. */
    static constexpr size_t kMaxDims = 8;

    /** @brief Construct a scalar (0-dimensional) shape. */
    Shape() = default;

    /**
     * @brief Construct a shape from an initializer list of dimensions.
     *
     * @param shape initializer list of dimension sizes
     */
    Shape(std::initializer_list<size_t> shape) { initialize(shape.begin(), shape.size()); }

    /**
     * @brief Construct a shape from a vector of dimensions.
     *
     * @param shape vector of dimension sizes
     */
    Shape(const std::vector<size_t> &shape) { initialize(shape.data(), shape.size()); }

    /**
     * @brief Construct a 1-dimensional shape.
     *
     * @param dim size of the single dimension
     */
    Shape(const size_t dim) { initialize(&dim, 1); }

    /**
     * @brief Construct a shape from variadic dimension arguments.
     *
     * @tparam ARGS dimension types (must be convertible to size_t)
     * @param args dimension sizes
     */
    template <std::integral... ARGS>
        requires(sizeof...(ARGS) > 0)
    Shape(ARGS... args) {
        const std::array<size_t, sizeof...(ARGS)> dims{static_cast<size_t>(args)...};
        initialize(dims.data(), dims.size());
    }

    /**
     * @brief Get the memory offset from the tensor indices.
     *
     * @tparam ARGS index types
     * @param idx tensor index
     * @param args remaining tensor indices
     * @return size_t - offset of the element in the memory.
     */
    template <typename... ARGS>
    [[nodiscard]] auto operator()(size_t idx, ARGS... args) const -> size_t {
        const std::array<size_t, 1 + sizeof...(ARGS)> index{idx, static_cast<size_t>(args)...};
        if (isScalar()) {
            assert(index.size() == 1 && idx == 0);
            return 0;
        }
        assert(index.size() <= m_num_dims);
        const size_t first = m_num_dims - index.size(); // fewer indices address the trailing dimensions
        size_t result = 0;
        for (size_t i = 0; i < index.size(); ++i) {
            assert(index[i] < m_shape[first + i]);
            result += index[i] * m_stride[first + i];
        }
        return result;
    }

    /**
     * @brief Get shape at given dimension index
     *
     * @param idx dimension index
     * @return size_t - shape of the given dimension.
     */
    [[nodiscard]] auto operator[](size_t idx) const -> size_t {
        requireDim(idx);
        return m_shape[idx];
    }

    /**
     * @brief Distance in elements between neighbours along the given dimension.
     *
     * @param idx dimension index
     */
    [[nodiscard]] auto stride(size_t idx) const -> size_t {
        requireDim(idx);
        return m_stride[idx];
    }

    /**
     * @brief Shape of the sub-tensor at the given leading indices. Strides are preserved.
     *
     * For Shape(2,3,5) with stride = {15,5,1}:
     *   slice(1)     -> Shape(3,5), stride = {5,1}
     *   slice(1,1)   -> Shape(5),   stride = {1}
     *   slice(1,1,2) -> scalar
     *
     * @tparam ARGS index types
     * @param idx index of the first dimension
     * @param args indices of the following dimensions
     * @return Shape with 1 + sizeof...(args) fewer dimensions
     */
    template <typename... ARGS>
    [[nodiscard]] auto slice([[maybe_unused]] size_t idx, [[maybe_unused]] ARGS... args) const -> Shape {
        constexpr size_t dropped = 1 + sizeof...(ARGS);
        assert(dropped <= m_num_dims);
        Shape result;
        result.m_num_dims = m_num_dims - dropped;
        for (size_t i = 0; i < result.m_num_dims; ++i) {
            result.m_shape[i] = m_shape[i + dropped];
            result.m_stride[i] = m_stride[i + dropped];
        }
        result.updateContiguous();
        return result;
    }

    /**
     * @brief Memory offset of the sub-tensor at the given leading indices, see slice().
     *
     * For Shape(2,3,5) with stride = {15,5,1}: offset(1) = 15, offset(1,1) = 20, offset(1,1,2) = 22.
     *
     * @tparam ARGS index types
     * @param idx index of the first dimension
     * @param args indices of the following dimensions
     * @return size_t - offset in elements from the beginning of the original tensor.
     */
    template <typename... ARGS>
    [[nodiscard]] auto offset(size_t idx, ARGS... args) const -> size_t {
        const std::array<size_t, 1 + sizeof...(ARGS)> index{idx, static_cast<size_t>(args)...};
        assert(index.size() <= m_num_dims);
        size_t result = 0;
        for (size_t i = 0; i < index.size(); ++i) {
            assert(index[i] < m_shape[i]);
            result += index[i] * m_stride[i];
        }
        return result;
    }

    /**
     * @brief Memory offset of the element at a row-major position, whatever the strides.
     *
     * @param index position in row-major order, below numElements()
     */
    [[nodiscard]] auto flatOffset(size_t index) const -> size_t {
        if (m_contiguous) {
            return index;
        }
        size_t result = 0;
        for (size_t i = m_num_dims; i-- > 0;) {
            result += (index % m_shape[i]) * m_stride[i];
            index /= m_shape[i];
        }
        return result;
    }

    /**
     * @brief Swap two dimensions.
     *
     * @throws std::out_of_range if a dimension does not exist
     */
    [[nodiscard]] auto transpose(size_t dim0, size_t dim1) const -> Shape {
        requireDim(dim0);
        requireDim(dim1);
        Shape result(*this);
        std::swap(result.m_shape[dim0], result.m_shape[dim1]);
        std::swap(result.m_stride[dim0], result.m_stride[dim1]);
        result.updateContiguous();
        return result;
    }

    /**
     * @brief Keep only `length` entries of one dimension.
     *
     * @throws std::out_of_range if the dimension does not exist or is smaller than length
     */
    [[nodiscard]] auto narrow(size_t dim, size_t length) const -> Shape {
        requireDim(dim);
        if (length > m_shape[dim]) {
            throw std::out_of_range("Shape::narrow: length " + std::to_string(length) + " exceeds dimension size " + std::to_string(m_shape[dim]));
        }
        Shape result(*this);
        result.m_shape[dim] = length;
        result.updateContiguous();
        return result;
    }

    /**
     * @brief Split one dimension into several, e.g. (2, 12) into (2, 3, 4) with unflatten(-1, {3, 4}).
     *
     * @param dim dimension to split; negative ones count from the end
     * @param sizes the new dimensions
     * @throws std::out_of_range if the dimension does not exist
     * @throws std::invalid_argument if the product of sizes is not the size of the dimension
     */
    [[nodiscard]] auto unflatten(int dim, const Shape &sizes) const -> Shape {
        const size_t split = resolveDim(dim);
        if (sizes.isScalar() || sizes.size() != m_shape[split]) {
            throw std::invalid_argument("unflatten: the new sizes must multiply to " + std::to_string(m_shape[split]));
        }
        if (m_num_dims - 1 + sizes.m_num_dims > kMaxDims) {
            throw std::invalid_argument("Shape: at most " + std::to_string(kMaxDims) + " dimensions are supported");
        }
        Shape result;
        const auto add = [&result](size_t size, size_t stride) {
            result.m_shape[result.m_num_dims] = size;
            result.m_stride[result.m_num_dims++] = stride;
        };
        for (size_t i = 0; i < m_num_dims; ++i) {
            if (i != split) {
                add(m_shape[i], m_stride[i]);
                continue;
            }
            for (size_t j = 0; j < sizes.m_num_dims; ++j) {
                add(sizes.m_shape[j], sizes.m_stride[j] * m_stride[split]);
            }
        }
        result.updateContiguous();
        return result;
    }

    /**
     * @brief Join the dimensions startDim to endDim, e.g. (2, 3, 4) into (2, 12) with flatten(1).
     *
     * @param startDim first dimension to join; negative ones count from the end
     * @param endDim last dimension to join
     * @throws std::out_of_range if a dimension does not exist, or startDim comes after endDim
     * @throws std::invalid_argument if the elements to join do not follow each other in memory, e.g. after transpose()
     */
    [[nodiscard]] auto flatten(int startDim = 0, int endDim = -1) const -> Shape {
        const size_t start = resolveDim(startDim);
        const size_t end = resolveDim(endDim);
        if (start > end) {
            throw std::out_of_range("flatten: startDim must not come after endDim");
        }
        size_t joined = m_shape[end];
        size_t stride = m_stride[end];
        for (size_t i = end; i-- > start;) {
            if (joined == 1) {
                stride = m_stride[i]; // the stride of a dimension of size 1 is never used
            } else if (m_shape[i] != 1 && m_stride[i] != joined * stride && size() != 0) {
                throw std::invalid_argument("flatten: these dimensions are not contiguous, make a packed copy with contiguous() first");
            }
            joined *= m_shape[i];
        }
        Shape result(*this);
        result.m_shape[start] = joined;
        result.m_stride[start] = stride;
        std::copy(m_shape.begin() + end + 1, m_shape.begin() + m_num_dims, result.m_shape.begin() + start + 1);
        std::copy(m_stride.begin() + end + 1, m_stride.begin() + m_num_dims, result.m_stride.begin() + start + 1);
        result.m_num_dims = m_num_dims - (end - start);
        result.updateContiguous();
        return result;
    }

    /**
     * @brief The same dimensions except for the last one, with contiguous row-major strides.
     *
     * @throws std::out_of_range for a scalar shape
     */
    [[nodiscard]] auto withLastDim(size_t size) const -> Shape {
        requireDim(0);
        Shape result(*this);
        result.m_shape[m_num_dims - 1] = size;
        result.setPackedStrides();
        return result;
    }

    /**
     * @brief The same dimensions followed by one more, with contiguous row-major strides.
     *
     * @throws std::invalid_argument if the shape already has kMaxDims dimensions
     */
    [[nodiscard]] auto withExtraDim(size_t size) const -> Shape {
        if (m_num_dims == kMaxDims) {
            throw std::invalid_argument("Shape: at most " + std::to_string(kMaxDims) + " dimensions are supported");
        }
        Shape result(*this);
        result.m_shape[result.m_num_dims++] = size;
        result.setPackedStrides();
        return result;
    }

    /** @brief The same dimensions with contiguous row-major strides. */
    [[nodiscard]] auto packed() const -> Shape {
        Shape result(*this);
        result.setPackedStrides();
        return result;
    }

    /**
     * @brief Total number of elements in the shape (1 for scalars).
     *
     * @return size_t total element count
     */
    [[nodiscard]] auto size() const -> size_t {
        size_t result = 1;
        for (size_t i = 0; i < m_num_dims; ++i) {
            result *= m_shape[i];
        }
        return result;
    }

    /**
     * @brief Number of dimensions.
     *
     * @return size_t dimension count
     */
    [[nodiscard]] auto numDims() const -> size_t { return m_num_dims; }

    /** @brief Total number of elements, same as size(). */
    [[nodiscard]] auto numElements() const -> size_t { return size(); }

    /** @brief Get the dimension sizes as a vector. Allocates; prefer operator[] in hot code. */
    [[nodiscard]] auto shapeVec() const -> std::vector<size_t> { return {m_shape.begin(), m_shape.begin() + m_num_dims}; }

    /** @brief Get the stride values as a vector. Allocates; prefer stride() in hot code. */
    [[nodiscard]] auto strideVec() const -> std::vector<size_t> { return {m_stride.begin(), m_stride.begin() + m_num_dims}; }

    /**
     * @brief Compare dimensions. Strides are ignored: use isContiguous() to check the memory layout.
     *
     * @param other shape to compare against
     * @return true if both shapes have the same dimensions
     */
    [[nodiscard]] bool operator==(const Shape &other) const {
        return m_num_dims == other.m_num_dims && std::equal(m_shape.begin(), m_shape.begin() + m_num_dims, other.m_shape.begin());
    }

    /** @brief Check if the elements are laid out in row-major order without gaps. */
    [[nodiscard]] bool isContiguous() const { return m_contiguous; }

    /** @brief Check if this shape represents a scalar (0 dimensions). */
    [[nodiscard]] bool isScalar() const { return m_num_dims == 0; }

 private:
    void initialize(const size_t *dims, size_t numDims) {
        if (numDims > kMaxDims) {
            throw std::invalid_argument("Shape supports at most " + std::to_string(kMaxDims) + " dimensions, got " + std::to_string(numDims));
        }
        m_num_dims = numDims;
        std::copy(dims, dims + numDims, m_shape.begin());
        setPackedStrides();
    }

    /** @brief Row-major strides, e.g. Shape(C,H,W) has strides (H*W, W, 1). */
    void setPackedStrides() {
        size_t stride = 1;
        for (size_t i = m_num_dims; i-- > 0;) {
            m_stride[i] = stride;
            stride *= m_shape[i];
        }
        m_contiguous = true;
    }

    void updateContiguous() {
        m_contiguous = true;
        size_t expected = 1;
        for (size_t i = m_num_dims; i-- > 0;) {
            // The stride of a dimension of size 1 is never used, so it doesn't matter.
            if (m_shape[i] != 1 && m_stride[i] != expected) {
                m_contiguous = false;
            }
            expected *= m_shape[i];
        }
        if (expected == 0) {
            m_contiguous = true; // no elements
        }
    }

    /** @brief Turn a dimension that may be negative, counting from the end, into an index. */
    [[nodiscard]] auto resolveDim(int dim) const -> size_t {
        const auto rank = static_cast<int>(m_num_dims);
        if (dim < -rank || dim >= rank) {
            throw std::out_of_range("Shape: dimension " + std::to_string(dim) + " is out of range for " + std::to_string(rank) + " dimensions");
        }
        return static_cast<size_t>(dim < 0 ? dim + rank : dim);
    }

    void requireDim(size_t dim) const {
        if (dim >= m_num_dims) {
            throw std::out_of_range("Shape: dimension " + std::to_string(dim) + " is out of range for " + std::to_string(m_num_dims) + " dimensions");
        }
    }

    std::array<size_t, kMaxDims> m_shape{};
    std::array<size_t, kMaxDims> m_stride{};
    size_t m_num_dims = 0;
    bool m_contiguous = true;
};

/**
 * @brief Stream insertion operator for printing a Shape.
 *
 * @param os output stream
 * @param shape shape to print
 * @return std::ostream& the output stream
 */
inline std::ostream &operator<<(std::ostream &os, const Shape &shape) {
    os << "[";
    if (shape.isScalar()) {
        os << "scalar";
    } else {
        for (size_t i = 0; i < shape.numDims(); ++i) {
            if (i > 0) {
                os << ", ";
            }
            os << shape[i];
        }
    }
    os << "]";
    return os;
}

/**
 * @brief TensorView is a tensor accessor which does not own the memory but can be used to access the data in the tensor.
 *
 * TODO preprend the operators with a macro which is basically `__host__ __device__` to use with CUDA.
 *
 * @tparam T datatype
 */
template <class T>
class TensorView {
 public:
    using value_type = T;                                       ///< datatype
    using reference = value_type &;                             ///< reference type
    using const_reference = const value_type &;                 ///< const reference type
    using pointer = value_type *;                               ///< pointer type
    using const_pointer = const value_type *;                   ///< const pointer type
    using size_type = size_t;                                   ///< size type
    using ptr = typename std::shared_ptr<TensorView<T>>;        ///< shared pointer type
    using unique_ptr = typename std::unique_ptr<TensorView<T>>; ///< unique pointer type

    /** @brief Default construct a null (unbound) view. Must be rebound via operator= before use. */
    TensorView() : m_data(nullptr), m_shape() {}

    /**
     * @brief Construct a TensorView from a raw pointer and shape.
     *
     * @param data pointer to the tensor data (not owned)
     * @param shape shape describing the tensor dimensions
     */
    TensorView(pointer data, const Shape &shape) : m_data(data), m_shape(shape) {}

    /**
     * @brief Access an element using multi-dimensional indices.
     *
     * @tparam ARGS index types
     * @param args tensor indices
     * @return reference to the element
     */
    template <typename... ARGS>
    auto operator()(ARGS... args) -> reference {
        assert(m_data != nullptr);
        return *(m_data + m_shape(args...));
    }

    /**
     * @brief Const access an element using multi-dimensional indices.
     *
     * @tparam ARGS index types
     * @param args tensor indices
     * @return const reference to the element
     */
    template <typename... ARGS>
    auto operator()(ARGS... args) const -> const_reference {
        assert(m_data != nullptr);
        return *(m_data + m_shape(args...));
    }

    /**
     * @brief Access an element by its row-major position, following strides.
     *
     * @param index row-major position
     * @return reference to the element
     */
    auto operator[](size_t index) -> reference {
        assert(index < m_shape.numElements());
        return *(m_data + m_shape.flatOffset(index));
    }

    /**
     * @brief Const access an element by its row-major position, following strides.
     *
     * @param index row-major position
     * @return const reference to the element
     */
    auto operator[](size_t index) const -> const_reference {
        assert(index < m_shape.numElements());
        return *(m_data + m_shape.flatOffset(index));
    }

    /**
     * @brief Get a sub-view (slice) of this tensor along the leading dimensions.
     *
     * @tparam ARGS index types
     * @param idx first dimension index
     * @param args remaining dimension indices
     * @return TensorView<T> a view into the sliced region
     */
    template <typename... ARGS>
    [[nodiscard]] auto slice(size_t idx, ARGS... args) -> TensorView<T> {
        pointer begin = data();
        size_t offset = m_shape.offset(idx, args...);
        Shape new_shape = m_shape.slice(idx, args...);
        return {begin + offset, new_shape};
    }

    template <typename... ARGS>
    auto slice(size_t idx, ARGS... args) const -> TensorView<T> {
        size_t offset = m_shape.offset(idx, args...);
        Shape new_shape = m_shape.slice(idx, args...);
        return {const_cast<pointer>(data()) + offset, new_shape};
    }

    /**
     * @brief Return a new view of the same data with a different shape.
     *
     * @param shape new shape (must have the same number of elements)
     * @return TensorView<T> reshaped view
     * @throws std::invalid_argument if this view is not contiguous or the element counts differ
     */
    [[nodiscard]] auto view(const Shape &shape) const -> TensorView<T> {
        if (!isContiguous()) {
            throw std::invalid_argument("view: tensor is not contiguous, make a packed copy with contiguous() first");
        }
        if (numElements() != shape.numElements()) {
            throw std::invalid_argument("view: cannot view " + std::to_string(numElements()) + " elements as " + std::to_string(shape.numElements()));
        }
        return {const_cast<pointer>(data()), shape.packed()};
    }

    /**
     * @brief Return a view of the same data with two dimensions swapped. Usually not contiguous.
     *
     * @param dim0 first dimension
     * @param dim1 second dimension
     * @throws std::out_of_range if a dimension does not exist
     */
    [[nodiscard]] auto transpose(size_t dim0, size_t dim1) const -> TensorView<T> { return {const_cast<pointer>(data()), m_shape.transpose(dim0, dim1)}; }

    /**
     * @brief Return a view of entries start .. start + length - 1 of one dimension.
     *
     * @param dim dimension to restrict
     * @param start first entry to keep
     * @param length number of entries to keep
     * @throws std::out_of_range if the range does not fit in the dimension
     */
    [[nodiscard]] auto narrow(size_t dim, size_t start, size_t length) const -> TensorView<T> {
        const size_t available = m_shape[dim];
        if (start > available || length > available - start) {
            throw std::out_of_range("narrow: range [" + std::to_string(start) + ", " + std::to_string(start) + " + " + std::to_string(length) +
                                    ") does not fit in a dimension of size " + std::to_string(available));
        }
        return {const_cast<pointer>(data()) + (start * m_shape.stride(dim)), m_shape.narrow(dim, length)};
    }

    /**
     * @brief Return a view with one dimension split into several, e.g. (seq, 32) as (seq, 4, 8) with unflatten(-1, {4, 8}).
     *
     * See Shape::unflatten. Works for any view, also if it is not contiguous.
     */
    [[nodiscard]] auto unflatten(int dim, const Shape &sizes) const -> TensorView<T> { return {const_cast<pointer>(data()), m_shape.unflatten(dim, sizes)}; }

    /**
     * @brief Return a view with the dimensions startDim to endDim joined, e.g. (seq, 4, 8) as (seq, 32) with flatten(1).
     *
     * See Shape::flatten. Unlike PyTorch, this never copies, and throws if it would have to.
     */
    [[nodiscard]] auto flatten(int startDim = 0, int endDim = -1) const -> TensorView<T> {
        return {const_cast<pointer>(data()), m_shape.flatten(startDim, endDim)};
    }

    /** @brief Get the shape of this tensor view. */
    [[nodiscard]] auto shape() const -> const Shape & { return m_shape; }

    /** @brief Get the total number of elements. */
    [[nodiscard]] auto size() const -> size_t { return m_shape.size(); }

    /**
     * @brief Set a new shape for this view.
     *
     * @param shape new shape to assign
     */
    auto setShape(const Shape &shape) { m_shape = shape; }

    /** @brief Get a const pointer to the underlying data. */
    [[nodiscard]] auto data() const -> const_pointer { return m_data; }

    /** @brief Get a mutable pointer to the underlying data. */
    [[nodiscard]] auto data() -> pointer { return m_data; }

    /**
     * @brief Set the underlying data pointer.
     *
     * @param p new data pointer
     */
    auto setData(pointer p) { m_data = p; }

    /** @brief Get the total number of elements. */
    [[nodiscard]] auto numElements() const -> size_t { return m_shape.numElements(); }

    /** @brief Get the total size in bytes. */
    [[nodiscard]] auto numBytes() const -> size_t { return numElements() * sizeof(value_type); }

    /** @brief Check if the tensor memory layout is contiguous. */
    [[nodiscard]] auto isContiguous() const -> bool { return m_shape.isContiguous(); }

    /**
     * @brief Extract the scalar value from a rank-0 view.
     *
     * @return T the stored scalar
     */
    [[nodiscard]] value_type item() const {
        assert(m_shape.isScalar());
        return (*this)[0];
    }

    TensorView &operator+=(value_type val) {
        for (size_t i = 0; i < size(); ++i) {
            (*this)[i] += val;
        }
        return *this;
    }

    TensorView &operator-=(value_type val) {
        for (size_t i = 0; i < size(); ++i) {
            (*this)[i] -= val;
        }
        return *this;
    }

    TensorView &operator*=(value_type val) {
        for (size_t i = 0; i < size(); ++i) {
            (*this)[i] *= val;
        }
        return *this;
    }

    TensorView &operator/=(value_type val) {
        for (size_t i = 0; i < size(); ++i) {
            (*this)[i] /= val;
        }
        return *this;
    }

 private:
    pointer m_data;
    Shape m_shape;
};

/**
 * @brief A range of one dimension, for Tensor::operator[]. Slice(2, 5) is 2:5 in Python, and Slice() is a single colon: everything.
 */
struct Slice {
    static constexpr size_t kEnd = static_cast<size_t>(-1); ///< up to the end of the dimension

    Slice() = default;
    explicit Slice(size_t startIndex, size_t endIndex = kEnd) : start(startIndex), end(endIndex) {}

    size_t start = 0;
    size_t end = kEnd; // the first entry that is not included
};

/**
 * @brief Copy the elements of one view into the memory of another one of the same shape. Both may be strided.
 */
template <class Device, class T>
void copyElements(const TensorView<T> &source, TensorView<T> &target) {
    const Shape &from = source.shape();
    const Shape &to = target.shape();
    const size_t count = from.size();
    if (count == 0) {
        return;
    }
    // Copy the longest contiguous runs: everything, one row at a time, or single elements.
    const size_t last = from.numDims() - 1; // only used for strided views, which have dimensions
    size_t run = 1;
    if (from.isContiguous() && to.isContiguous()) {
        run = count;
    } else if (from.stride(last) == 1 && to.stride(last) == 1) {
        run = from[last];
    }
    for (size_t i = 0; i < count; i += run) {
        Device::copy(source.data() + from.flatOffset(i), target.data() + to.flatOffset(i), run);
    }
}

/**
 * @brief Part of a tensor, from Tensor::operator[]. A view, except that assigning to it copies values into the tensor, as in PyTorch.
 */
template <class Device, class T>
class TensorSlice : public TensorView<T> {
 public:
    explicit TensorSlice(const TensorView<T> &view) : TensorView<T>(view) {}
    TensorSlice(const TensorSlice &) = default;
    ~TensorSlice() = default;

    /**
     * @brief Copy values into this part of the tensor.
     *
     * @param values must not overlap with this part
     * @throws std::invalid_argument if the shapes differ: there is no broadcasting
     */
    TensorSlice &operator=(const TensorView<T> &values) {
        if (values.shape() != this->shape()) {
            throw std::invalid_argument("assignment to a slice: both sides must have the same shape");
        }
        copyElements<Device, T>(values, *this);
        return *this;
    }
    TensorSlice &operator=(const TensorSlice &values) {
        return *this = static_cast<const TensorView<T> &>(values);
    } // NOLINT(bugprone-unhandled-self-assignment)
};

/**
 * @brief Throw unless every view is contiguous. Kernels read raw pointers and ignore strides, so ops call this first.
 *
 * @param where name of the operation, for the error message
 * @param views views to check
 * @throws std::invalid_argument if a view is not contiguous
 */
template <typename... T>
void requireContiguous(const char *where, const TensorView<T> &...views) {
    if (!(views.isContiguous() && ...)) {
        throw std::invalid_argument(std::string(where) + ": tensor is not contiguous, make a packed copy with contiguous() first");
    }
}

/**
 * @brief Concept satisfied by any lazy expression that can be evaluated into a
 * Tensor<Device, T>. An expression must expose:
 *   - outputShape() -> Shape  (determines allocation size)
 *   - evalInto(TensorView<T>&) -> void  (writes the result)
 *
 * Used by Tensor::operator=(const E&) to accept expression templates while
 * rejecting arbitrary types with a clear error at the call site.
 */
template <typename E, class Device, typename T>
concept TensorExpr = requires(const E &expr, TensorView<T> &out) {
    { expr.outputShape() } -> std::convertible_to<Shape>;
    { expr.evalInto(out) } -> std::same_as<void>;
};

/**
 * @brief N Dimensional tensor.
 *
 * @tparam Device device on which the tensor memory is stored.
 * @tparam T datatype.
 */
template <class Device, class T>
class Tensor : public TensorView<T> {
 public:
    using super = TensorView<T>;
    using value_type = typename super::value_type;                  ///< datatype
    using reference = value_type &;                                 ///< reference type
    using const_reference = const value_type &;                     ///< const reference type
    using pointer = value_type *;                                   ///< pointer type
    using size_type = size_t;                                       ///< size type
    using ptr = typename std::shared_ptr<Tensor<Device, T>>;        ///< shared pointer type
    using unique_ptr = typename std::unique_ptr<Tensor<Device, T>>; ///< unique pointer type

    /** @brief Construct an empty tensor with no shape or data. */
    Tensor() : TensorView<T>(nullptr, Shape()), m_memory({}) {}

    /**
     * @brief Construct a non-owning Tensor that borrows from an existing TensorView.
     *
     * m_memory stays empty; the caller retains ownership.
     * The source TensorView must outlive this Tensor.
     *
     * @param view the TensorView to borrow from
     */
    Tensor(TensorView<T> view) : TensorView<T>(view), m_memory({}) {}

    /**
     * @brief Borrow from a TensorView without copying data or touching m_memory.
     *
     * Only updates the shape and data pointer; ownership stays with the source.
     * The source TensorView must outlive this Tensor.
     *
     * @param view the TensorView to borrow from
     */
    Tensor &operator=(TensorView<T> view) {
        this->setShape(view.shape());
        this->setData(view.data());
        return *this;
    }

    /**
     * @brief Assign a scalar value, reshaping to size-1.
     *
     * @param val the scalar value to assign
     */
    Tensor &operator=(value_type val) {
        reShape(Shape());
        (*this)[0] = val;
        return *this;
    }

    /**
     * @brief Evaluate a lazy expression into this tensor.
     *
     * Allocates (or re-allocates) only when the tensor has no data or the output shape changes; subsequent
     * calls with the same shape are allocation-free — just computation.
     * Device is checked at the call site via the requires clause, so the
     * right backend kernel is always selected.
     *
     * @param expr expression with outputShape() and evalInto(Tensor<Device,T>&)
     * @throws std::invalid_argument if this tensor borrows a non-contiguous view of the output shape
     */
    template <typename E>
        requires TensorExpr<E, Device, T>
    Tensor &operator=(const E &expr) {
        // An empty tensor already has a scalar's shape, so also check that there is memory to write to.
        if (this->data() == nullptr || this->shape() != expr.outputShape()) {
            reShape(expr.outputShape());
        }
        requireContiguous("assignment", *this);
        expr.evalInto(*this);
        return *this;
    }
    /**
     * @brief Copy construct a Tensor, deep-copying the data.
     *
     * The copy always owns its buffer and is contiguous, even when `other` borrows from a strided TensorView.
     *
     * @param other tensor to copy from
     */
    Tensor(const Tensor &other) : TensorView<T>(nullptr, other.shape().packed()), m_memory(other.data() != nullptr ? other.size() : 0) {
        if (other.data() != nullptr) {
            this->setData(m_memory.data());
            pack(other);
        }
    }

    /**
     * @brief Move construct a Tensor, transferring ownership of the buffer.
     *
     * If `other` borrows from a TensorView, the new Tensor borrows the same data.
     *
     * @param other tensor to move from
     */
    Tensor(Tensor &&other) noexcept : TensorView<T>(other.data(), other.shape()), m_memory(std::move(other.m_memory)) { other.setData(nullptr); }

    using super::operator[]; // x[i], a single element

    /**
     * @brief Get a part of this tensor: x[{Slice(), Slice(2, 5)}] is x[:, 2:5] in Python.
     *
     * The result shares this tensor's memory. Assigning to it changes this tensor: x[{Slice(), Slice(2, 5)}] = y.
     *
     * @param slices one for each dimension, starting with the first. Dimensions without one are kept whole
     * @throws std::out_of_range if a slice does not fit. Python would shorten it instead
     */
    [[nodiscard]] auto operator[](std::initializer_list<Slice> slices) const -> TensorSlice<Device, T> {
        TensorView<T> result(*this);
        size_t dim = 0;
        for (const Slice &slice : slices) {
            if (dim == this->shape().numDims()) {
                throw std::out_of_range("Tensor: more slices than dimensions");
            }
            const size_t end = slice.end == Slice::kEnd ? this->shape()[dim] : slice.end;
            if (slice.start > end) {
                throw std::out_of_range("Tensor: a slice ends before it starts");
            }
            result = result.narrow(dim, slice.start, end - slice.start);
            ++dim;
        }
        return TensorSlice<Device, T>(result);
    }

    // Not supported: use copyFrom() to copy another tensor, or assign a TensorView to borrow from it.
    Tensor &operator=(const Tensor &other) = delete;
    Tensor &operator=(Tensor &&other) = delete;

    ~Tensor() = default;

    /**
     * @brief Construct a Tensor by copying data from a raw pointer.
     *
     * @param ptr pointer to source data
     * @param shape shape of the tensor
     */
    Tensor(const pointer ptr, const Shape &shape) : TensorView<T>(nullptr, shape.packed()), m_memory(shape.size()) {
        this->setData(m_memory.data());
        copyFrom(ptr, this->numElements());
    }

    /**
     * @brief Construct a Tensor with the given shape (uninitialized data).
     *
     * @param shape shape of the tensor
     */
    Tensor(const Shape &shape) : TensorView<T>(nullptr, shape.packed()), m_memory(shape.size()) { this->setData(m_memory.data()); }

    /**
     * @brief Construct a Tensor with the given shape and initial values.
     *
     * @param shape shape of the tensor
     * @param values vector of initial values (size must match shape)
     */
    Tensor(const Shape &shape, std::vector<value_type> &values) : TensorView<T>(nullptr, shape.packed()), m_memory(values) { this->setData(m_memory.data()); }

    /**
     * @brief Construct a scalar Tensor holding a single value.
     *
     * @param val the scalar value to store
     */
    Tensor(value_type val) : TensorView<T>(nullptr, Shape()), m_memory(1) {
        this->setData(m_memory.data());
        (*this)[0] = val;
    }

    /**
     * @brief Reshape the tensor, reallocating memory if needed.
     *
     * @param shape new shape
     */
    void reShape(const Shape &shape) {
        this->setShape(shape.packed());
        m_memory.resize(shape.size());
        this->setData(m_memory.data());
    }

    /** @brief Return a packed, owning copy, e.g. to pass a strided view to an op. */
    [[nodiscard]] auto contiguous() const -> Tensor { return Tensor(*this); }

    /**
     * @brief Copy data from a raw pointer into this tensor's elements, including borrowed ones.
     *
     * @param src source pointer
     * @param numElements number of elements to copy, at most size()
     * @throws std::invalid_argument if this tensor is not contiguous or too small
     */
    void copyFrom(const value_type *src, size_t numElements) {
        requireContiguous("copyFrom", *this);
        if (numElements > this->size()) {
            throw std::invalid_argument("copyFrom: " + std::to_string(numElements) + " elements do not fit in a tensor of " + std::to_string(this->size()));
        }
        Device::copy(src, this->data(), numElements);
    }

    /**
     * @brief Copy data and shape from a TensorView into memory owned by this tensor. The result is contiguous.
     *
     * A tensor that was borrowing stops doing so; the memory it borrowed is left unchanged.
     *
     * @param tensor source tensor view; must not point into this tensor's own memory
     */
    void copyFrom(const TensorView<value_type> &tensor) {
        reShape(tensor.shape());
        pack(tensor);
    }

 private:
    /** @brief Copy the elements of a view of the same shape into this contiguous tensor. */
    void pack(const TensorView<value_type> &source) { copyElements<Device, T>(source, *this); }

    Memory<Device, value_type> m_memory; // a memory buffer owned by the tensor.
};

} // namespace transformers_lite