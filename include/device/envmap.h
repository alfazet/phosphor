#ifndef PHOSPHOR_ENVMAP_H
#define PHOSPHOR_ENVMAP_H

#ifdef __OPENCL_C_VERSION__

#include "common/constants.h"
#include "common/typedefs.h"
#include "device/texture_sampling.h"

inline float4 sample_envmap(__global const f32 *envmap_data, u32 width, u32 height, float4 dir) {
    if (width == 0 || height == 0)
        return BLACK;

    float4 d = normalize(dir);
    f32 theta = acos(clamp(d.y, -1.0f, 1.0f));
    f32 phi = atan2(d.z, d.x);
    f32 u = (phi + PI) / (2.0f * PI);
    u = u - floor(u);
    f32 v = clamp(theta / PI, 0.0f, 1.0f);

    BilinearSampleCoords bc = compute_bilinear_coords(u, v, width, height, false);

    u32 i00 = 3u * (bc.y0 * width + bc.x0);
    u32 i10 = 3u * (bc.y0 * width + bc.x1);
    u32 i01 = 3u * (bc.y1 * width + bc.x0);
    u32 i11 = 3u * (bc.y1 * width + bc.x1);

    float4 c00 = (float4)(envmap_data[i00], envmap_data[i00 + 1], envmap_data[i00 + 2], 0.0f);
    float4 c10 = (float4)(envmap_data[i10], envmap_data[i10 + 1], envmap_data[i10 + 2], 0.0f);
    float4 c01 = (float4)(envmap_data[i01], envmap_data[i01 + 1], envmap_data[i01 + 2], 0.0f);
    float4 c11 = (float4)(envmap_data[i11], envmap_data[i11 + 1], envmap_data[i11 + 2], 0.0f);

    return bilinear_mix(c00, c10, c01, c11, bc.tx, bc.ty);
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_ENVMAP_H
