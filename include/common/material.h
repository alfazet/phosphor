#ifndef PHOSPHOR_MATERIAL_H
#define PHOSPHOR_MATERIAL_H

#include "common/constants.h"
#include "common/typedefs.h"

typedef struct GPU_ALIGN UvTransform {
    float2 uv_offset;
    float2 uv_scale;
    // 2 * 2 * 4 = 16

    f32 uv_rotation;
    // 1 * 4 = 4

    // total: 20
    u8 _padding[12];
} UvTransform;

#define UV_SLOT_DIFF 0u
#define UV_SLOT_EMIS 1u
#define UV_SLOT_NORM 2u
#define UV_SLOT_OCCLUSION 3u
#define UV_SLOT_METAL_ROUGH 4u
#define UV_SLOT_TRANSMISSION 5u
#define UV_SLOT_COUNT 6u

typedef struct GPU_ALIGN UvTransformBlock {
    UvTransform slots[UV_SLOT_COUNT];
    // 6 * 32 = 192
} UvTransformBlock;

typedef struct GPU_ALIGN Material {
    float4 base_color;
    float4 emissive;
    float4 att_color;
    float4 specular_color;
    // 4 * 4 * 4 = 64

    f32 metallic;
    f32 roughness;
    f32 transmission;
    f32 specular;
    f32 ior;
    f32 att_dist;
    f32 thickness;
    // 7 * 4 = 28

    u32 diff_index;
    u32 emis_index;
    u32 norm_index;
    u32 occlusion_index;
    u32 metal_rough_index;
    u32 transmission_index;
    // 6 * 4 = 24

    // total: 116
    u8 _padding[12];
} Material;

#ifdef __OPENCL_C_VERSION__

#include "common/constants.h"
#include "common/texture_meta.h"
#include "device/texture_sampling.h"

inline float srgb_to_linear_ch(float4 c) { return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f); }

// IEC 61966-2-1 sRGB transfer curve
inline float4 srgb_to_linear(float4 c) { return (float4)(srgb_to_linear_ch(c.x), srgb_to_linear_ch(c.y), srgb_to_linear_ch(c.z), c.w); }

inline float2 apply_uv_transform(float2 uv, float2 offset, float2 scale, f32 rotation) {
    float2 scaled = uv * scale;
    f32 cos_r = cos(rotation);
    f32 sin_r = sin(rotation);
    float2 rotated = (float2)(cos_r * scaled.x - sin_r * scaled.y, sin_r * scaled.x + cos_r * scaled.y);

    return rotated + offset;
}

inline float4 sample_texture(__global const TextureMeta *tex_meta, __global const u8 *tex_atlas, u32 index, float2 uv) {
    if (index == NO_TEXTURE)
        return WHITE;

    TextureMeta meta = tex_meta[index];
    u32 w = meta.width;
    u32 h = meta.height;
    if (w == 0 || h == 0)
        return WHITE;

    f32 u = uv.x - floor(uv.x);
    f32 v = 1.0f - (uv.y - floor(uv.y));
    BilinearSampleCoords bc = compute_bilinear_coords(u, v, w, h, true);

    u32 idx00 = meta.atlas_offset + (bc.y0 * w + bc.x0) * meta.channels;
    u32 idx01 = meta.atlas_offset + (bc.y1 * w + bc.x0) * meta.channels;
    u32 idx10 = meta.atlas_offset + (bc.y0 * w + bc.x1) * meta.channels;
    u32 idx11 = meta.atlas_offset + (bc.y1 * w + bc.x1) * meta.channels;

    float4 c00 = (float4)((f32)tex_atlas[idx00], (f32)tex_atlas[idx00 + 1], (f32)tex_atlas[idx00 + 2], 255.0f) / 255.0f;
    float4 c01 = (float4)((f32)tex_atlas[idx01], (f32)tex_atlas[idx01 + 1], (f32)tex_atlas[idx01 + 2], 255.0f) / 255.0f;
    float4 c10 = (float4)((f32)tex_atlas[idx10], (f32)tex_atlas[idx10 + 1], (f32)tex_atlas[idx10 + 2], 255.0f) / 255.0f;
    float4 c11 = (float4)((f32)tex_atlas[idx11], (f32)tex_atlas[idx11 + 1], (f32)tex_atlas[idx11 + 2], 255.0f) / 255.0f;

    return bilinear_mix(c00, c10, c01, c11, bc.tx, bc.ty);
}

inline float4 sample_texture_uv(__global const TextureMeta *tex_meta, __global const u8 *tex_atlas,
                                __global const UvTransformBlock *uv_transforms, u32 mat_index, u32 tex_index, float2 uv,
                                u32 transform_slot) {
    UvTransform slot = uv_transforms[mat_index].slots[transform_slot];
    float2 transformed = apply_uv_transform(uv, slot.uv_offset, slot.uv_scale, slot.uv_rotation);

    return sample_texture(tex_meta, tex_atlas, tex_index, transformed);
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_MATERIAL_H
