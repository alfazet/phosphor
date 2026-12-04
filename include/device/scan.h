#ifndef PHOSPHOR_SCAN_H
#define PHOSPHOR_SCAN_H

#ifdef __OPENCL_C_VERSION__

#include "common/constants.h"
#include "common/typedefs.h"

#define TILE_IDX(i) ((i) + ((i) / SH_MEM_BANKS))

// runs an exclusive scan over `n_elements` starting at `input_offset` in `input`
// and writes the scanned values to `output` starting at `output_offset`
//
// returns the total sum of the scanned chunk in `sh_thread_sums[SCAN_WG_SIZE - 1]`
inline u32 scan_workgroup_chunk(__global const u32 *input, u32 input_offset, u32 n_elements, __global u32 *output,
                                __local u32 *sh_tile, __local u32 *sh_thread_sums) {
    u32 local_tid = get_local_id(0);

    for (u32 i = 0; i < SCAN_ELEMENTS_PER_THREAD; i++) {
        u32 local_idx = local_tid + i * SCAN_WG_SIZE;
        u32 global_idx = input_offset + local_idx;
        sh_tile[TILE_IDX(local_idx)] = (global_idx < n_elements) ? input[global_idx] : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    u32 start_idx = local_tid * SCAN_ELEMENTS_PER_THREAD;
    u32 sum = 0;
    for (u32 i = 0; i < SCAN_ELEMENTS_PER_THREAD; i++) {
        u32 prev = sh_tile[TILE_IDX(start_idx + i)];
        sh_tile[TILE_IDX(start_idx + i)] = sum;
        sum += prev;
    }
    sh_thread_sums[local_tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (u32 stride = 1; stride < SCAN_WG_SIZE; stride *= 2) {
        u32 prev = (local_tid >= stride) ? sh_thread_sums[local_tid - stride] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        sh_thread_sums[local_tid] += prev;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    u32 offset = (local_tid > 0) ? sh_thread_sums[local_tid - 1] : 0;
    for (u32 i = 0; i < SCAN_ELEMENTS_PER_THREAD; i++)
        sh_tile[TILE_IDX(start_idx + i)] += offset;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (u32 i = 0; i < SCAN_ELEMENTS_PER_THREAD; i++) {
        u32 local_idx = local_tid + i * SCAN_WG_SIZE;
        u32 global_idx = input_offset + local_idx;
        if (global_idx < n_elements)
            output[global_idx] = sh_tile[TILE_IDX(local_idx)];
    }

    return sh_thread_sums[SCAN_WG_SIZE - 1];
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_SCAN_H
