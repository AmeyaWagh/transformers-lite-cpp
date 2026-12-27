#include <sstream>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <transformers-lite/core/tensor.hpp>

namespace py = pybind11;
using namespace transformers_lite;

namespace {

using FloatTensor = Tensor<CPU, float>;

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
    return py::array_t<float>(tensor.shape().shapeVec(), tensor.data(), owner);
}

} // namespace

PYBIND11_MODULE(transformers_lite, m) {
    m.doc() = "Python bindings for transformers-lite, intended for testing against NumPy and PyTorch.";

    py::class_<FloatTensor>(m, "Tensor", "A float32 CPU tensor that owns its data.")
        .def(py::init(&tensorFromArray), py::arg("array"), "Copy a float32 NumPy array.")
        .def_property_readonly("shape", &shapeTuple)
        .def_property_readonly("ndim", [](const FloatTensor &self) { return self.shape().numDims(); })
        .def_property_readonly("size", [](const FloatTensor &self) { return self.size(); })
        .def("numpy", &arrayView, "Return a writable array that shares this tensor's memory.")
        .def(
            "copy", [](const FloatTensor &self) { return FloatTensor(self); }, "Return an independent copy.")
        .def("__repr__", [](const FloatTensor &self) {
            std::ostringstream out;
            out << "Tensor(shape=" << self.shape() << ", dtype=float32)";
            return out.str();
        });
}
