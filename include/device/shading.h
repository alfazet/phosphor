#ifndef PHOSPHOR_SHADING_H
#define PHOSPHOR_SHADING_H

#ifdef __OPENCL_C_VERSION__

#include "common/constants.h"
#include "common/material.h"
#include "common/random.h"
#include "common/texture_meta.h"
#include "common/typedefs.h"
#include "common/utils.h"
#include "device/bsdfs.h"

typedef struct ShadingContext {
    float4 base_color;
    float4 emissive;
    float4 shading_normal;
    f32 metallic;
    f32 roughness;
    f32 transmission;
    f32 occlusion;
    f32 ior;
} ShadingContext;

typedef struct IorStack {
    f32 ior[IOR_STACK_SIZE];
    u32 cur;
} IorStack;

inline void init_ior_stack(IorStack *stack, f32 initial_ior) {
    stack->cur = 0;
    stack->ior[0] = initial_ior;
}

inline f32 current_ior(const IorStack *stack) { return stack->ior[stack->cur]; }

inline f32 target_ior(const IorStack *stack, f32 inside_ior, bool front_face) {
    if (front_face)
        return inside_ior;
    return (stack->cur == 0) ? AIR_IOR : stack->ior[stack->cur - 1];
}

inline void update_ior_stack(IorStack *stack, f32 inside_ior, bool front_face) {
    if (front_face) {
        if (stack->cur < IOR_STACK_SIZE - 1) {
            stack->cur++;
            stack->ior[stack->cur] = inside_ior;
        }
    } else {
        if (stack->cur > 0)
            stack->cur--;
    }
}

inline float4 apply_normal_map(float4 map_sample, float4 geom_normal, float4 tangent, float4 bitangent) {
    float4 n_ts = (float4)(map_sample.x * 2.0f - 1.0f, map_sample.y * 2.0f - 1.0f, map_sample.z * 2.0f - 1.0f, 0.0f);
    float4 perturbed = n_ts.x * tangent + n_ts.y * bitangent + n_ts.z * geom_normal;
    f32 len = length(perturbed);

    return (len > EPS) ? (perturbed / len) : geom_normal;
}

// evaluate all material parameters at a surface hit point by sampling textures
//
// returns a struct with:
//   base_color
//   emissive       – emitted radiance (for emissive meshes)
//   metallic       – 0 = dielectric, 1 = metallic
//   roughness      – roughness
//   transmission   – fraction of light that passes through
//   occlusion      - how much area is blocked from lights
//   ior            – index of refraction
//   shading_normal – new normal after applying the normal map
inline ShadingContext evaluate_material(const Material *mat, u32 mat_index, float2 uv, float4 geom_normal,
                                        float4 tangent, float4 bitangent, __global const TextureMeta *tex_meta,
                                        __global const u8 *tex_atlas, __global const UvTransformBlock *uv_transforms,
                                        float4 vol_trans) {
    ShadingContext ctx;

    ctx.base_color = mat->base_color;
    if (mat->diff_index != NO_TEXTURE) {
        float4 tex =
            sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->diff_index, uv, UV_SLOT_DIFF);
        ctx.base_color *= srgb_to_linear(tex);
    }

    ctx.emissive = mat->emissive;
    if (mat->emis_index != NO_TEXTURE) {
        float4 tex =
            sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->emis_index, uv, UV_SLOT_EMIS);
        ctx.emissive *= srgb_to_linear(tex);
    }

    ctx.metallic = mat->metallic;
    ctx.roughness = mat->roughness;
    if (mat->metal_rough_index != NO_TEXTURE) {
        float4 mr = sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->metal_rough_index, uv,
                                      UV_SLOT_METAL_ROUGH);
        ctx.metallic *= mr.z;  // B channel
        ctx.roughness *= mr.y; // G channel
    }
    ctx.roughness = clamp(ctx.roughness, MIN_ROUGHNESS, 1.0f);

    ctx.transmission = mat->transmission;
    if (mat->transmission_index != NO_TEXTURE) {
        float4 tex = sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->transmission_index, uv,
                                       UV_SLOT_TRANSMISSION);
        ctx.transmission *= tex.r;
    }

    ctx.occlusion = 1.0f;
    if (mat->occlusion_index != NO_TEXTURE) {
        float4 occ = sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->occlusion_index, uv,
                                       UV_SLOT_OCCLUSION);
        ctx.occlusion = occ.r; // R channel
    }

    ctx.ior = mat->ior;

    ctx.shading_normal = geom_normal;
    if (mat->norm_index != NO_TEXTURE) {
        float4 map_sample =
            sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->norm_index, uv, UV_SLOT_NORM);
        ctx.shading_normal = apply_normal_map(map_sample, geom_normal, tangent, bitangent);
    }

    return ctx;
}

inline float4 beer_lambert(float4 att_color, f32 att_dist, f32 travel) {
    if (att_dist < EPS)
        return WHITE;
    float4 sigma =
        (float4)(-log(fmax(att_color.x, EPS)), -log(fmax(att_color.y, EPS)), -log(fmax(att_color.z, EPS)), 0.0f) /
        att_dist;

    return (float4)(exp(-sigma.x * travel), exp(-sigma.y * travel), exp(-sigma.z * travel), 0.0f);
}

// diffuse scatter: store the photon and scatter the ray
#define BSDF_DIFFUSE 0
// metallic reflection: store the photon and reflect the ray
#define BSDF_METALLIC 1
// Fresnel dielectric reflection: don't store the photon and reflect the ray
#define BSDF_FRESNEL 2
// transmission (after refraction): don't store the photon and refract the ray
#define BSDF_TRANSMIT 3

typedef struct BsdfSample {
    float4 dir;
    float4 throughput;
    u32 event;
} BsdfSample;

inline BsdfSample sample_bsdf(RngState *rng, const ShadingContext *ctx, float4 shading_normal, float4 geom_normal,
                              float4 view, IorStack *ior_stack, bool front_face) {
    BsdfSample s;
    float4 h = ggx_sample_vndf(rng, shading_normal, geom_normal, view, ctx->roughness);
    f32 alpha = ctx->roughness * ctx->roughness;

    if (random_float(rng) < ctx->metallic) {
        // metallic reflection
        s.dir = safe_reflect(-view, h, geom_normal);
        f32 cos_l = fmax(0.0f, dot(s.dir, shading_normal));
        f32 g1_l = smith_g1_ggx(cos_l, alpha);
        s.throughput = fresnel4(ctx->base_color, -view, h) * g1_l;
        s.event = BSDF_METALLIC;
        return s;
    }

    f32 ior_1 = current_ior(ior_stack);
    f32 ior_2 = target_ior(ior_stack, ctx->ior, front_face);
    f32 fr = fresnel_refracted(ior_1, ior_2, -view, h);

    f32 r_diel = random_float(rng);
    if (r_diel < fr) {
        // dielectric reflection
        s.dir = safe_reflect(-view, h, geom_normal);
        f32 cos_l = fmax(0.0f, dot(s.dir, shading_normal));
        f32 g1_l = smith_g1_ggx(cos_l, alpha);
        s.throughput = (float4)(g1_l, g1_l, g1_l, 0.0f);
        s.event = BSDF_FRESNEL;
        return s;
    }

    f32 r_trans = (r_diel - fr) / fmax(1.0f - fr, EPS);
    if (r_trans < ctx->transmission) {
        // dielectric transmission
        bool tir;
        float4 refracted = refract(-view, h, ior_1, ior_2, &tir);
        if (tir) {
            s.dir = safe_reflect(-view, h, geom_normal);
            f32 cos_l = fmax(0.0f, dot(s.dir, shading_normal));
            f32 g1_l = smith_g1_ggx(cos_l, alpha);
            s.throughput = (float4)(g1_l, g1_l, g1_l, 0.0f);
            s.event = BSDF_FRESNEL;
            return s;
        }
        bool transmitted = dot(refracted, h) < 0.0f;
        if (transmitted)
            update_ior_stack(ior_stack, ctx->ior, front_face);
        s.dir = refracted;
        f32 cos_l = fmax(0.0f, fabs(dot(refracted, shading_normal)));
        f32 g1_l = smith_g1_ggx(cos_l, alpha);
        s.throughput = ctx->base_color * g1_l;
        s.event = BSDF_TRANSMIT;
        return s;
    }

    // diffuse
    s.dir = random_in_unit_hemisphere(rng, shading_normal);
    if (dot(s.dir, geom_normal) <= 0.0f)
        s.dir = random_in_unit_hemisphere(rng, geom_normal);
    s.throughput = ctx->base_color;
    s.event = BSDF_DIFFUSE;

    return s;
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_SHADING_H
