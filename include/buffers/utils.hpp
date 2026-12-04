#ifndef PHOSPHOR_BUFFERS_UTILS_HPP
#define PHOSPHOR_BUFFERS_UTILS_HPP

#include "common/typedefs.h"
#include "host/opencl_ctx.hpp"

#include <vector>

inline cl::Buffer copy_to_dev_buf(ClContext &ctx, const void *data, u32 count, u32 item_size) {
    if (count == 0) {
        // OpenCL rejects zero-byte allocations, and confusingly reports the same error code
        // as "exceeds max alloc size". At least one item should always be allocated.
        std::vector<u8> dummy(item_size, 0);
        return cl::Buffer(ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, item_size, dummy.data());
    }

    return cl::Buffer(ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, static_cast<usize>(count) * item_size,
                      const_cast<void *>(data));
}

template <typename T> inline cl::Buffer copy_vector_to_device(ClContext &ctx, const std::vector<T> &vec) {
    return copy_to_dev_buf(ctx, vec.data(), static_cast<u32>(vec.size()), sizeof(T));
}

template <typename T> inline cl::Buffer alloc_zeroed_buffer(ClContext &ctx, u32 count) {
    usize byte_size = static_cast<usize>(count) * sizeof(T);
    cl::Buffer buf(ctx.context, CL_MEM_READ_WRITE, byte_size);
    ctx.queue.enqueueFillBuffer(buf, static_cast<u8>(0), 0, byte_size);
    return buf;
}

#endif // PHOSPHOR_BUFFERS_UTILS_HPP

