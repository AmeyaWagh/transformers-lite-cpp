#pragma once
#include <concepts>
#include <cstddef>

namespace transformers_lite {

/**
 * @brief Concept constraining a compute backend, for element type T.
 *
 * A conforming backend (e.g. CPU) must expose:
 *   - Allocator<T>            — an allocator for T
 *   - fill(T*, size_t, T)     — fill a range with a value
 *   - copy(const T*, T*, size_t) — copy elements src → dest; converts if the types differ
 *   - get(T*, size_t) -> T&   — indexed element access
 *
 * Its compute ops are a specialization of Ops, see below.
 */
template <class Backend, class T>
concept ComputeBackend = requires(T *ptr, const T *cptr, std::size_t len, T val, std::size_t idx) {
    typename Backend::template Allocator<T>;
    { Backend::fill(ptr, len, val) } -> std::same_as<void>;
    { Backend::copy(cptr, ptr, len) } -> std::same_as<void>;
    { Backend::get(ptr, idx) } -> std::same_as<T &>;
};

/**
 * @brief The compute ops of a backend. Each backend specializes this struct, e.g. Ops<CPU, T> in ops/cpu_ops.hpp.
 *
 * The expressions in ops/exprs.hpp call Ops<Device, T>::method(...), so they work with any backend.
 */
template <class Device, typename T>
struct Ops;

} // namespace transformers_lite
