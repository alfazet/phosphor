#ifndef PHOSPHOR_TEXTURE_SAMPLING_H
#define PHOSPHOR_TEXTURE_SAMPLING_H

#ifdef __OPENCL_C_VERSION__

#include "common/typedefs.h"

typedef struct BilinearSampleCoords {
    u32 x0, x1;
    u32 y0, y1;
    f32 tx, ty;
} BilinearSampleCoords;

inline BilinearSampleCoords compute_bilinear_coords(f32 u, f32 v, u32 width, u32 height, bool wrap_y) {
    BilinearSampleCoords c;
    f32 fx = u * (f32)width - 0.5f;
    f32 fy = v * (f32)height - 0.5f;

    i32 ix = (i32)floor(fx);
    i32 iy = (i32)floor(fy);
    c.tx = fx - (f32)ix;
    c.ty = fy - (f32)iy;

    c.x0 = (u32)(((ix % (i32)width) + (i32)width) % (i32)width);
    c.x1 = (c.x0 + 1u) % width;
    if (wrap_y) {
        c.y0 = (u32)(((iy % (i32)height) + (i32)height) % (i32)height);
        c.y1 = (c.y0 + 1u) % height;
    } else {
        c.y0 = (u32)clamp(iy, 0, (i32)height - 1);
        c.y1 = (u32)clamp(iy + 1, 0, (i32)height - 1);
    }

    return c;
}

inline float4 bilinear_mix(float4 c00, float4 c10, float4 c01, float4 c11, f32 tx, f32 ty) {
    float4 c0 = mix(c00, c10, tx);
    float4 c1 = mix(c01, c11, tx);
    return mix(c0, c1, ty);
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_TEXTURE_SAMPLING_H

