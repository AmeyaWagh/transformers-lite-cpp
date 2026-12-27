#include <gtest/gtest.h>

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
            t(i, j) = static_cast<float>(i * 3 + j);
        }
    }

    EXPECT_FLOAT_EQ(t(0, 0), 0.0f);
    EXPECT_FLOAT_EQ(t(0, 2), 2.0f);
    EXPECT_FLOAT_EQ(t(1, 0), 3.0f);
    EXPECT_FLOAT_EQ(t(1, 2), 5.0f);
}

TEST(OpsTest, Matmul) {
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

    xout = matmul(x, w);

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
