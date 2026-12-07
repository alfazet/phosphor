#ifndef PHOSPHOR_PHOTON_HASH_H
#define PHOSPHOR_PHOTON_HASH_H

#include "common/bounding_box.h"
#include "common/constants.h"
#include "common/typedefs.h"

#define INVALID_GRID_CELL 0u

// https://courses.csail.mit.edu/18.337/2012/projects/sherry_wu_paper.pdf
typedef struct GPU_ALIGN SpatialHashGrid {
    float4 origin;
    float4 cell_sizes;
    u32 grid_res;
    // 2 * 4 * 4 + 4 = 36

    // total: 36
    u8 _padding[12];
} SpatialHashGrid;

inline u32 cell_index_for_pos(const float4 pos, const SpatialHashGrid grid) {
    u32 grid_res = grid.grid_res;
    f32 fx = (pos.x - grid.origin.x) / grid.cell_sizes.x;
    f32 fy = (pos.y - grid.origin.y) / grid.cell_sizes.y;
    f32 fz = (pos.z - grid.origin.z) / grid.cell_sizes.z;

    if (fx < 0.0f || fy < 0.0f || fz < 0.0f || fx >= (f32)grid_res || fy >= (f32)grid_res || fz >= (f32)grid_res) {
        return INVALID_GRID_CELL;
    }

    u32 x = (u32)fx;
    u32 y = (u32)fy;
    u32 z = (u32)fz;

    // +1 reserves cell 0 as INVALID_GRID_CELL
    return grid_res * grid_res * x + grid_res * y + z + 1;
}

#ifndef __OPENCL_C_VERSION__

#include "host/glm_bundle.hpp"

inline SpatialHashGrid build_spatial_hash_grid(const BoundingBox &bbox, u32 grid_res) {
    SpatialHashGrid grid{};
    grid.grid_res = grid_res;
    grid.origin = (float4){bbox.min.x, bbox.min.y, bbox.min.z, 0.0f};
    grid.cell_sizes.x = glm::max((bbox.max.x - bbox.min.x) / grid_res, MIN_CELL_SIZE);
    grid.cell_sizes.y = glm::max((bbox.max.y - bbox.min.y) / grid_res, MIN_CELL_SIZE);
    grid.cell_sizes.z = glm::max((bbox.max.z - bbox.min.z) / grid_res, MIN_CELL_SIZE);

    return grid;
}

#endif // __OPENCL_C_VERSION__

#ifdef __OPENCL_C_VERSION__

#include "common/utils.h"
#include "device/encoding.h"

inline void gather_photon_flux(const float4 pos, const float4 surf_normal, const SpatialHashGrid grid,
                               __global const u32 *cell_start, __global const u32 *cell_end,
                               __global const float4 *photon_pos, __global const u32 *photon_power,
                               __global const u32 *photon_dir, f32 search_r_sq, float4 *out_flux, f32 *out_weight_sum) {
    *out_flux = BLACK;
    *out_weight_sum = 0.0f;

    f32 search_r = sqrt(fmax(search_r_sq, 0.0f));
    i32 res = (i32)grid.grid_res;
    i32 min_cx = max(0, (i32)floor((pos.x - search_r - grid.origin.x) / grid.cell_sizes.x));
    i32 max_cx = min(res - 1, (i32)floor((pos.x + search_r - grid.origin.x) / grid.cell_sizes.x));
    i32 min_cy = max(0, (i32)floor((pos.y - search_r - grid.origin.y) / grid.cell_sizes.y));
    i32 max_cy = min(res - 1, (i32)floor((pos.y + search_r - grid.origin.y) / grid.cell_sizes.y));
    i32 min_cz = max(0, (i32)floor((pos.z - search_r - grid.origin.z) / grid.cell_sizes.z));
    i32 max_cz = min(res - 1, (i32)floor((pos.z + search_r - grid.origin.z) / grid.cell_sizes.z));

    for (i32 cx = min_cx; cx <= max_cx; cx++) {
        u32 cell_x_base = grid.grid_res * grid.grid_res * (u32)cx + 1u;
        for (i32 cy = min_cy; cy <= max_cy; cy++) {
            u32 cell_xy_base = cell_x_base + grid.grid_res * (u32)cy;
            for (i32 cz = min_cz; cz <= max_cz; cz++) {
                u32 h = cell_xy_base + (u32)cz;
                u32 start = cell_start[h];
                u32 end = cell_end[h];
                if (start == end)
                    continue;

                for (u32 p_idx = start; p_idx < end; p_idx++) {
                    float4 d = pos - photon_pos[p_idx];
		    float4 proj = dot(d, surf_normal);
		    float4 tan = d - proj;

                    f32 proj_sq = dot(proj, proj);
                    f32 tan_sq = dot(tan, tan);
                    f32 d_sq = dot(d, d);

                    if (tan_sq >= search_r_sq || proj_sq >= (search_r_sq / CYLINDER_WIDTH_HEIGHT_RATIO))
                        continue;

                    float4 p_dir = decode_oct(photon_dir[p_idx]);
                    if (dot(p_dir, surf_normal) > 0.0f)
                        continue;

                    // gaussian filter, see constants definition for reference
                    f32 w = GAUSS_ALPHA *
                            (1.0f - (1.0f - native_exp(-GAUSS_BETA * d_sq / (2.0f * search_r_sq))) / GAUSS_DENOM);
                    *out_flux += w * decode_rgbe(photon_power[p_idx]);
                    *out_weight_sum += w;
                }
            }
        }
    }
}
#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_PHOTON_HASH_H
