#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/tensor.hpp>

using namespace transformers_lite;

TEST(ShapeTest, OneDimensional) {
    Shape s(5);
    EXPECT_EQ(s.numDims(), 1);
    EXPECT_EQ(s[0], 5);
    EXPECT_EQ(s.size(), 5);
}

TEST(ShapeTest, TwoDimensional) {
    Shape s(3, 4);
    EXPECT_EQ(s.numDims(), 2);
    EXPECT_EQ(s[0], 3);
    EXPECT_EQ(s[1], 4);
    EXPECT_EQ(s.size(), 12);
}

TEST(TensorTest, CreateAndAccess) {
    Tensor<CPU, float> t(Shape(4));
    t(0) = 1.0f;
    t(1) = 2.0f;
    t(2) = 3.0f;
    t(3) = 4.0f;

    EXPECT_FLOAT_EQ(t(0), 1.0f);
    EXPECT_FLOAT_EQ(t(1), 2.0f);
    EXPECT_FLOAT_EQ(t(2), 3.0f);
    EXPECT_FLOAT_EQ(t(3), 4.0f);
}

TEST(TensorTest, BracketAccess) {
    Tensor<CPU, float> t(Shape(3));
    t[0] = 10.0f;
    t[1] = 20.0f;
    t[2] = 30.0f;

    EXPECT_FLOAT_EQ(t[0], 10.0f);
    EXPECT_FLOAT_EQ(t[1], 20.0f);
    EXPECT_FLOAT_EQ(t[2], 30.0f);
}

TEST(TensorTest, TwoDimensionalAccess) {
    Tensor<CPU, float> t(Shape(2, 3));
    // Fill with row-major values
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            t(i, j) = static_cast<float>((i * 3) + j);
        }
    }

    EXPECT_FLOAT_EQ(t(0, 0), 0.0f);
    EXPECT_FLOAT_EQ(t(0, 2), 2.0f);
    EXPECT_FLOAT_EQ(t(1, 0), 3.0f);
    EXPECT_FLOAT_EQ(t(1, 2), 5.0f);
}

TEST(OpsTest, Linear) {
    // W (2,3) @ x (3,) -> xout (2,)
    // W = [[1,2,3],[4,5,6]], x = [1,1,1]
    // xout = [6, 15]
    Tensor<CPU, float> w(Shape(2, 3));
    w(0, 0) = 1.0f;
    w(0, 1) = 2.0f;
    w(0, 2) = 3.0f;
    w(1, 0) = 4.0f;
    w(1, 1) = 5.0f;
    w(1, 2) = 6.0f;

    Tensor<CPU, float> x(Shape(3));
    x(0) = 1.0f;
    x(1) = 1.0f;
    x(2) = 1.0f;

    Tensor<CPU, float> xout(Shape(2));

    xout = linear(x, w);

    EXPECT_FLOAT_EQ(xout(0), 6.0f);
    EXPECT_FLOAT_EQ(xout(1), 15.0f);
}

// ── Copy / move ───────────────────────────────────────────────────────────────

TEST(TensorCopyMoveTest, CopyOfOwningTensorIsIndependent) {
    std::vector<float> values{1.0f, 2.0f, 3.0f};
    Tensor<CPU, float> src(Shape(3), values);
    Tensor<CPU, float> copy(src);

    ASSERT_NE(copy.data(), nullptr);
    EXPECT_NE(copy.data(), src.data());
    src(0) = 9.0f;
    EXPECT_FLOAT_EQ(copy(0), 1.0f);
    EXPECT_FLOAT_EQ(copy(2), 3.0f);
}

TEST(TensorCopyMoveTest, CopyOfBorrowedTensorOwnsItsData) {
    std::vector<float> buffer{1.0f, 2.0f, 3.0f, 4.0f};
    Tensor<CPU, float> borrowed(TensorView<float>(buffer.data(), Shape(2, 2)));
    Tensor<CPU, float> copy(borrowed);

    ASSERT_NE(copy.data(), nullptr);
    EXPECT_NE(copy.data(), buffer.data());
    EXPECT_EQ(copy.shape(), Shape(2, 2));
    buffer[3] = 9.0f;
    EXPECT_FLOAT_EQ(copy(1, 1), 4.0f);
}

TEST(TensorCopyMoveTest, CopyOfReboundTensorUsesViewedData) {
    std::vector<float> buffer{1.0f, 2.0f, 3.0f};
    Tensor<CPU, float> tensor(Shape(2)); // owns a smaller, unrelated buffer
    tensor = TensorView<float>(buffer.data(), Shape(3));
    Tensor<CPU, float> copy(tensor);

    ASSERT_NE(copy.data(), nullptr);
    ASSERT_EQ(copy.size(), 3);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_FLOAT_EQ(copy.data()[i], buffer[i]);
    }
}

TEST(TensorCopyMoveTest, MoveOfOwningTensorTransfersBuffer) {
    std::vector<float> values{1.0f, 2.0f, 3.0f};
    Tensor<CPU, float> src(Shape(3), values);
    const float *data = src.data();
    Tensor<CPU, float> moved(std::move(src));

    EXPECT_EQ(moved.data(), data);
    EXPECT_FLOAT_EQ(moved(2), 3.0f);
    EXPECT_EQ(src.data(), nullptr);
}

TEST(TensorCopyMoveTest, MoveOfBorrowedTensorKeepsBorrowing) {
    std::vector<float> buffer{1.0f, 2.0f, 3.0f};
    Tensor<CPU, float> borrowed(TensorView<float>(buffer.data(), Shape(3)));
    Tensor<CPU, float> moved(std::move(borrowed));

    EXPECT_EQ(moved.data(), buffer.data());
    EXPECT_EQ(moved.shape(), Shape(3));
}

TEST(TensorCopyMoveTest, MoveOfReboundTensorKeepsBorrowing) {
    std::vector<float> buffer{1.0f, 2.0f, 3.0f};
    Tensor<CPU, float> tensor(Shape(2));
    tensor = TensorView<float>(buffer.data(), Shape(3));
    Tensor<CPU, float> moved(std::move(tensor));

    EXPECT_EQ(moved.data(), buffer.data());
}

TEST(TensorCopyMoveTest, EmptyTensorStaysEmpty) {
    Tensor<CPU, float> empty;
    Tensor<CPU, float> copy(empty);
    Tensor<CPU, float> moved(std::move(empty));

    EXPECT_EQ(copy.data(), nullptr);
    EXPECT_EQ(moved.data(), nullptr);
}

// ── Expression assignment ─────────────────────────────────────────────────────

TEST(TensorExprTest, ScalarResultIntoEmptyTensor) {
    Tensor<CPU, float> x(2.0f);
    Tensor<CPU, float> out; // has a scalar's shape but no memory

    out = x + x;

    ASSERT_NE(out.data(), nullptr);
    EXPECT_TRUE(out.shape().isScalar());
    EXPECT_FLOAT_EQ(out.item(), 4.0f);
}

TEST(TensorExprTest, ResultIntoMovedFromTensor) {
    std::vector<float> values{1.0f, 2.0f, 3.0f};
    Tensor<CPU, float> x(Shape(3), values);
    Tensor<CPU, float> out(Shape(3));
    Tensor<CPU, float> moved(std::move(out));

    out = x + x; // same shape as before the move, but the buffer is gone

    ASSERT_NE(out.data(), nullptr);
    EXPECT_FLOAT_EQ(out(2), 6.0f);
}

TEST(TensorCopyMoveTest, CopyFromIntoBorrowedTensor) {
    std::vector<float> buffer{1.0f, 2.0f, 3.0f};
    const std::vector<float> values{7.0f, 8.0f, 9.0f};

    // From a pointer: writes to the borrowed elements.
    Tensor<CPU, float> borrowed(TensorView<float>(buffer.data(), Shape(3)));
    borrowed.copyFrom(values.data(), 3);
    EXPECT_EQ(buffer, values);
    EXPECT_THROW(borrowed.copyFrom(values.data(), 4), std::invalid_argument);

    // From a view: takes its data and shape, and stops borrowing.
    std::vector<float> other{1.0f, 2.0f, 3.0f, 4.0f};
    borrowed.copyFrom(TensorView<float>(other.data(), Shape(2, 2)));
    EXPECT_EQ(borrowed.shape(), Shape(2, 2));
    EXPECT_FLOAT_EQ(borrowed(1, 1), 4.0f);
    EXPECT_EQ(buffer, values);
}

// ── Strided views ─────────────────────────────────────────────────────────────

// Shape(2, 3, 4) holding 0, 1, 2, ... so that element (i, j, k) is 12i + 4j + k
static Tensor<CPU, float> makeCube() {
    Tensor<CPU, float> t(Shape(2, 3, 4));
    for (size_t i = 0; i < t.size(); ++i) {
        t[i] = static_cast<float>(i);
    }
    return t;
}

TEST(ShapeTest, MaxDimensions) {
    EXPECT_EQ(Shape(std::vector<size_t>(8, 2)).size(), 256);
    EXPECT_THROW(Shape(std::vector<size_t>(9, 2)), std::invalid_argument);
}

TEST(ShapeTest, Contiguity) {
    EXPECT_TRUE(Shape().isContiguous());
    EXPECT_TRUE(Shape(2, 3, 4).isContiguous());
    EXPECT_FALSE(Shape(2, 3).transpose(0, 1).isContiguous());
    EXPECT_TRUE(Shape(2, 3).transpose(0, 1).packed().isContiguous());
    EXPECT_TRUE(Shape(1, 3).transpose(0, 1).isContiguous()); // moving a dimension of size 1 moves no data
    EXPECT_TRUE(Shape(4, 3).narrow(0, 2).isContiguous());
    EXPECT_FALSE(Shape(4, 3).narrow(1, 2).isContiguous());
    EXPECT_TRUE(Shape(4, 3).narrow(1, 2).slice(0).isContiguous());
}

TEST(StridedViewTest, Transpose) {
    auto t = makeCube();
    auto v = t.transpose(0, 2);
    EXPECT_EQ(v.shape(), Shape(4, 3, 2));
    EXPECT_EQ(v.size(), 24);
    size_t flat = 0;
    for (size_t k = 0; k < 4; ++k) {
        for (size_t j = 0; j < 3; ++j) {
            for (size_t i = 0; i < 2; ++i, ++flat) {
                EXPECT_EQ(v(k, j, i), t(i, j, k));
                EXPECT_EQ(v[flat], t(i, j, k));
                EXPECT_EQ(v.slice(k, j)(i), t(i, j, k));
                EXPECT_EQ(v.slice(k)(j, i), t(i, j, k));
                EXPECT_EQ(v.slice(k, j, i).item(), t(i, j, k));
            }
        }
    }
    EXPECT_TRUE(v.transpose(0, 2).isContiguous());
    EXPECT_THROW((void)t.transpose(0, 3), std::out_of_range);
}

TEST(StridedViewTest, Narrow) {
    auto t = makeCube();
    auto v = t.narrow(1, 1, 2);
    EXPECT_EQ(v.shape(), Shape(2, 2, 4));
    EXPECT_EQ(v.size(), 16);
    EXPECT_EQ(v(0, 0, 0), t(0, 1, 0));
    EXPECT_EQ(v(1, 1, 3), t(1, 2, 3));

    EXPECT_EQ(t.narrow(2, 4, 0).size(), 0);
    EXPECT_THROW((void)t.narrow(1, 2, 2), std::out_of_range);
    EXPECT_THROW((void)t.narrow(1, 4, 0), std::out_of_range);
    EXPECT_THROW((void)t.narrow(3, 0, 1), std::out_of_range);
    EXPECT_THROW((void)t.narrow(1, 1, SIZE_MAX), std::out_of_range);
}

TEST(StridedViewTest, Unflatten) {
    auto t = makeCube(); // (2, 3, 4)
    const auto v = t.unflatten(-1, {2, 2});
    EXPECT_EQ(v.shape(), Shape(2, 3, 2, 2));
    EXPECT_EQ(v(1, 2, 1, 0), t(1, 2, 2));
    EXPECT_EQ(t.unflatten(0, {2, 1}).shape(), Shape(2, 1, 3, 4));

    const auto strided = t.transpose(0, 2).unflatten(0, {2, 2}); // works without contiguous memory
    EXPECT_EQ(strided.shape(), Shape(2, 2, 3, 2));
    EXPECT_EQ(strided(1, 0, 2, 1), t(1, 2, 2));

    EXPECT_THROW((void)t.unflatten(-1, {3, 2}), std::invalid_argument);
    EXPECT_THROW((void)t.unflatten(3, {2, 2}), std::out_of_range);
}

TEST(StridedViewTest, Flatten) {
    auto t = makeCube(); // (2, 3, 4)
    EXPECT_EQ(t.flatten().shape(), Shape(24));
    EXPECT_EQ(t.flatten(1).shape(), Shape(2, 12));
    EXPECT_EQ(t.flatten(0, 1).shape(), Shape(6, 4));
    EXPECT_EQ(t.flatten(-2)(1, 6), t(1, 1, 2));
    EXPECT_EQ(t.unflatten(-1, {2, 2}).flatten(-2).shape(), t.shape());

    // Only the joined dimensions need to follow each other in memory.
    const auto columns = t.narrow(2, 0, 2);
    EXPECT_EQ(columns.flatten(0, 1).shape(), Shape(6, 2));
    EXPECT_EQ(columns.flatten(0, 1)(4, 1), t(1, 1, 1));
    EXPECT_THROW((void)columns.flatten(1), std::invalid_argument);
    EXPECT_THROW((void)t.transpose(0, 1).flatten(0, 1), std::invalid_argument);
    EXPECT_THROW((void)t.flatten(2, 1), std::out_of_range);
}

TEST(StridedViewTest, Slices) {
    auto t = makeCube();                      // (2, 3, 4)
    const auto v = t[{Slice(), Slice(1, 3)}]; // t[:, 1:3]
    EXPECT_EQ(v.shape(), Shape(2, 2, 4));
    EXPECT_EQ(v(1, 0, 3), t(1, 1, 3));
    EXPECT_EQ((t[{Slice(1), Slice(), Slice(0, 2)}].shape()), Shape(1, 3, 2)); // t[1:, :, :2]

    EXPECT_THROW((void)(t[{Slice(), Slice(1, 4)}]), std::out_of_range);
    EXPECT_THROW((void)(t[{Slice(2, 1)}]), std::out_of_range);
    EXPECT_THROW((void)(t[{Slice(), Slice(), Slice(), Slice()}]), std::out_of_range);
}

TEST(StridedViewTest, AssigningToASliceCopies) {
    auto t = makeCube(); // (2, 3, 4)
    const auto before = t.contiguous();
    std::vector<float> values(8);
    std::iota(values.begin(), values.end(), 100.0f);
    const Tensor<CPU, float> source(Shape(2, 1, 4), values);

    t[{Slice(), Slice(1, 2)}] = source; // t[:, 1:2] = source
    for (size_t i = 0; i < 2; ++i) {
        for (size_t k = 0; k < 4; ++k) {
            EXPECT_EQ(t(i, 1, k), source(i, 0, k));
            EXPECT_EQ(t(i, 0, k), before(i, 0, k));
            EXPECT_EQ(t(i, 2, k), before(i, 2, k));
        }
    }

    t[{Slice(), Slice(0, 1)}] = t[{Slice(), Slice(1, 2)}]; // from another slice
    EXPECT_EQ(t(1, 0, 3), source(1, 0, 3));

    Tensor<CPU, float> columns(t.transpose(1, 2)); // (2, 4, 3), rows are not contiguous
    columns[{Slice(), Slice(), Slice(2, 3)}] = source.transpose(1, 2);
    EXPECT_EQ(t(1, 2, 3), source(1, 0, 3));

    EXPECT_THROW((t[{Slice(), Slice(0, 2)}] = source), std::invalid_argument);
}

TEST(StridedViewTest, WritesReachTheOriginal) {
    auto t = makeCube();
    auto v = t.transpose(0, 1).narrow(0, 2, 1);
    v *= -1.0f;
    for (size_t i = 0; i < 2; ++i) {
        for (size_t k = 0; k < 4; ++k) {
            EXPECT_EQ(t(i, 2, k), -static_cast<float>((12 * i) + 8 + k));
            EXPECT_EQ(t(i, 1, k), static_cast<float>((12 * i) + 4 + k));
        }
    }
}

TEST(StridedViewTest, CopiesArePacked) {
    auto t = makeCube();
    // Rows stay contiguous in the first view but not in the second, which take different copy paths.
    for (const auto &view : {t.transpose(0, 1), t.transpose(1, 2), t.narrow(1, 1, 2)}) {
        Tensor<CPU, float> strided(view);
        ASSERT_FALSE(strided.isContiguous());
        EXPECT_EQ(strided.data(), view.data()); // borrows

        Tensor<CPU, float> assigned;
        assigned.copyFrom(view);
        const Tensor<CPU, float> copied(strided);
        const auto packed = strided.contiguous();
        for (const auto *copy : {&std::as_const(assigned), &copied, &packed}) {
            ASSERT_TRUE(copy->isContiguous());
            ASSERT_EQ(copy->shape(), view.shape());
            for (size_t i = 0; i < view.size(); ++i) {
                EXPECT_EQ(copy->data()[i], view[i]);
            }
        }
        EXPECT_TRUE((Tensor<CPU, float>(view.shape()).isContiguous())); // allocates packed memory
    }
}

TEST(StridedViewTest, ViewsForAttentionNeedNoCopy) {
    // A (seq_len, kv_dim) cache seen as (heads, pos + 1, head_dim)
    constexpr size_t seqLen = 5;
    constexpr size_t heads = 2;
    constexpr size_t headDim = 3;
    Tensor<CPU, float> cache(Shape(seqLen, heads * headDim));
    auto v = cache.view(Shape(seqLen, heads, headDim)).transpose(0, 1).narrow(1, 0, 4);
    EXPECT_EQ(v.shape(), Shape(heads, 4, headDim));
    EXPECT_EQ(v.shape().strideVec(), (std::vector<size_t>{headDim, heads * headDim, 1}));
    EXPECT_EQ(&v(1, 3, 2), &cache(3, 5));
}

TEST(StridedViewTest, NonContiguousTensorsAreRejected) {
    Tensor<CPU, float> square(Shape(3, 3));
    Tensor<CPU, float> bad(square.transpose(0, 1));
    Tensor<CPU, float> column(square.transpose(0, 1).slice(0)); // 1-D with stride 3
    Tensor<CPU, float> x(Shape(3));
    ASSERT_FALSE(column.isContiguous());

    EXPECT_THROW((void)(bad + square), std::invalid_argument);
    EXPECT_THROW((void)(square - bad), std::invalid_argument);
    EXPECT_THROW((void)(bad * square), std::invalid_argument);
    EXPECT_THROW((void)(square / bad), std::invalid_argument);
    EXPECT_THROW((void)linear(x, bad), std::invalid_argument);
    EXPECT_NO_THROW((void)matmul(x, bad)); // the transpose of a contiguous matrix is fine here
    EXPECT_THROW((void)matmul(column, square), std::invalid_argument);
    EXPECT_THROW((void)linear(column, square), std::invalid_argument);
    EXPECT_THROW((void)rmsNorm(column, x), std::invalid_argument);
    EXPECT_THROW((void)rmsNorm(x, column), std::invalid_argument);
    EXPECT_THROW((void)silu(bad), std::invalid_argument);
    EXPECT_THROW((void)rope(column, x, 0, 2), std::invalid_argument);
    EXPECT_THROW((void)rope(x, column, 0, 2), std::invalid_argument);
    EXPECT_THROW((void)bad.view(Shape(9)), std::invalid_argument);
    EXPECT_THROW((void)square.view(Shape(8)), std::invalid_argument);
    EXPECT_THROW(bad = square + square, std::invalid_argument); // would scramble the borrowed memory
    EXPECT_THROW(bad.copyFrom(square.data(), 9), std::invalid_argument);
}
