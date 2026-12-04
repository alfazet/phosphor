#include "common/constants.h"
#include "common/photon_hash.h"
#include "common/typedefs.h"

__kernel void gather_flux(
    // hit point and per-pixel state
    __global const float4 *hit_point_pos, __global const float4 *hit_point_normal,
    __global const float4 *hit_point_throughput, __global const float4 *hit_point_albedo_occ,
    __global const float4 *hit_point_direct, __global const float4 *hit_point_emission,
    __global const u8 *hit_point_valid, const u32 n_pixels,

    // sorted photon map buffers
    __global const float4 *sorted_photon_pos, __global const u32 *sorted_photon_power,
    __global const u32 *sorted_photon_dir, const u32 n_photons,

    // spatial hash
    __global const u32 *cell_start, __global const u32 *cell_end, const SpatialHashGrid grid,

    // sppm params
    const f32 sppm_alpha,

    // output
    __global float4 *accumulated_flux, __global f32 *sppm_photon_count, __global float4 *radiance) {

    u32 tid = get_global_id(0);
    if (tid >= n_pixels)
        return;

    float4 gathered_emission = hit_point_emission[tid];
    float4 radiance_so_far = radiance[tid];

    float4 r = (float4)(gathered_emission.xyz, 0.0f);
    if (!hit_point_valid[tid]) {
        radiance[tid] = radiance_so_far + r;
        return;
    }

    float4 direct = hit_point_direct[tid];
    r.xyz += direct.xyz;
    radiance[tid] = radiance_so_far + r;

    if (n_photons == 0)
        return;

    float4 flux_and_r_sq = accumulated_flux[tid];
    f32 photon_count_so_far = sppm_photon_count[tid];
    f32 r_sq = flux_and_r_sq.w;
    if (r_sq <= 0.0f)
        return;

    float4 new_flux = BLACK;
    f32 kernel_weight_sum = 0.0f; // `M` in the SPPM paper

    gather_photon_flux(hit_point_pos[tid], hit_point_normal[tid], grid, cell_start, cell_end, sorted_photon_pos,
                       sorted_photon_power, sorted_photon_dir, r_sq, &new_flux, &kernel_weight_sum);

    // SPPM update
    if (kernel_weight_sum > 0.0f) {
        f32 new_photon_count = photon_count_so_far + sppm_alpha * kernel_weight_sum;
        f32 ratio = new_photon_count / (photon_count_so_far + kernel_weight_sum);
        f32 new_radius_sq = r_sq * ratio;

        float4 albedo_occ = hit_point_albedo_occ[tid];
        float4 albedo = (float4)(albedo_occ.xyz, 0.0f);
        float4 contribution = hit_point_throughput[tid] * (albedo / PI) * new_flux * albedo_occ.w;

        float4 updated_flux = (flux_and_r_sq + contribution) * ratio;
        accumulated_flux[tid] = (float4)(updated_flux.xyz, new_radius_sq);
        sppm_photon_count[tid] = new_photon_count;
    }
}
