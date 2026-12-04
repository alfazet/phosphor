#include "common/constants.h"
#include "common/typedefs.h"
#include "device/scan.h"

// scans cell_counts[wg_id * SCAN_CHUNK_SIZE .. (wg_id + 1) * SCAN_CHUNK_SIZE] into cell_start,
// writing each chunk's total sum to chunk_sums[wg_id] in preparation for scan_big_chunks
__kernel __attribute__((reqd_work_group_size(SCAN_WG_SIZE, 1, 1))) void
scan_small_chunks(__global const u32 *cell_counts, const u32 n_cells, __global u32 *cell_start,
                  __global u32 *chunk_sums) {
    __local u32 sh_tile[SCAN_CHUNK_SIZE + SCAN_CHUNK_SIZE / SH_MEM_BANKS];
    __local u32 sh_thread_sums[SCAN_WG_SIZE];

    u32 wg_id = get_group_id(0);
    u32 chunk_total = scan_workgroup_chunk(cell_counts, wg_id * SCAN_CHUNK_SIZE, n_cells, cell_start, sh_tile, sh_thread_sums);
    if (get_local_id(0) == 0)
        chunk_sums[wg_id] = chunk_total;
}
