#include "common/photon_hash.h"
#include "common/typedefs.h"

__kernel void hash_photons(__global const float4 *photon_pos, const u32 n_photons, const SpatialHashGrid grid,
                           __global u32 *photon_hashes, __global u32 *cell_counts) {
    u32 tid = get_global_id(0);
    if (tid >= n_photons)
        return;

    u32 cell = cell_index_for_pos(photon_pos[tid], grid);
    photon_hashes[tid] = cell;
    atomic_inc(&cell_counts[cell]);
}
