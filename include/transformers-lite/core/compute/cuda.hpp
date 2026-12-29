#pragma once

#ifdef TRANSFORMERS_CUDA_ENABLED
#include <cuda_runtime.h>

#include "xpu.hpp" // IWYU pragma: export

namespace transformers_lite {

/** @brief CUDA compute backend. */
struct CUDA {
    // @TODO implement cuda allocator
};

} // namespace transformers_lite
#endif // TRANSFORMERS_CUDA_ENABLED
