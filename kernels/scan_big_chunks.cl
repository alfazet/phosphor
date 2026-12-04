#include "common/constants.h"
#include "common/typedefs.h"
#include "device/scan.h"

// scans small chunk sums produced by scan_small_chunks into big_chunk_sums
__kernel __attribute__((reqd_work_group_size(SCAN_WG_SIZE, 1, 1))) void
scan_big_chunks(__global const u32 *small_chunk_sums, const u32 n_small_chunks, __global u32 *big_chunk_sums) {
    __local u32 sh_tile[SCAN_CHUNK_SIZE + SCAN_CHUNK_SIZE / SH_MEM_BANKS];
    __local u32 sh_thread_sums[SCAN_WG_SIZE];

    scan_workgroup_chunk(small_chunk_sums, 0, n_small_chunks, big_chunk_sums, sh_tile, sh_thread_sums);
}
