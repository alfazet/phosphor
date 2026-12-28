#ifndef PHOSPHOR_RAY_STEP_H
#define PHOSPHOR_RAY_STEP_H

#ifdef __OPENCL_C_VERSION__

#include "common/constants.h"
#include "common/material.h"
#include "common/random.h"
#include "common/typedefs.h"
#include "device/shading.h"

inline float4 volume_transmittance_step(const IorStack *ior_stack, f32 hit_t) {
    if (ior_stack->cur == 0)
        return WHITE;
    const MediumEntry *med = &ior_stack->entries[ior_stack->cur];
    if (med->att_dist > EPS && med->att_dist < INF * 0.5f)
        return beer_lambert(med->att_color, med->att_dist, hit_t);
    return WHITE;
}

inline f32 rr_inv_q(RngState *rng, float4 throughput) {
    f32 q = clamp(fmax(throughput.x, fmax(throughput.y, throughput.z)), RR_MIN_Q, RR_MAX_Q);
    if (random_float(rng) > q)
        return 0.0f;
    return 1.0f / q;
}

inline float4 offset_ray_origin(float4 hit_pos, float4 next_dir, float4 geom_normal, f32 ray_offset) {
    float4 side = (dot(next_dir, geom_normal) > 0.0f) ? geom_normal : -geom_normal;
    return hit_pos + next_dir * ray_offset + side * ray_offset;
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_RAY_STEP_H

