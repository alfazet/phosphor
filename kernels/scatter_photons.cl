#include "common/typedefs.h"

// scatters photons into an order sorted by their spatial hash cell
__kernel void scatter_photons(__global const float4 *unsorted_photon_pos, __global const u32 *unsorted_photon_power,
                              __global const u32 *unsorted_photon_dir, __global const u32 *photon_hashes,
                              __global u32 *cell_end, const u32 n_photons, __global float4 *sorted_photon_pos,
                              __global u32 *sorted_photon_power, __global u32 *sorted_photon_dir) {
    u32 tid = get_global_id(0);
    if (tid >= n_photons)
        return;

    u32 cell = photon_hashes[tid];
    u32 dst = atomic_inc(&cell_end[cell]);

    sorted_photon_pos[dst] = unsorted_photon_pos[tid];
    sorted_photon_power[dst] = unsorted_photon_power[tid];
    sorted_photon_dir[dst] = unsorted_photon_dir[tid];
}
