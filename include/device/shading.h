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
    float4 specular_color;
    float4 shading_normal;
    f32 metallic;
    f32 roughness;
    f32 transmission;
    f32 specular;
    f32 occlusion;
    f32 ior;
    float4 att_color;
    f32 att_dist;
    f32 thickness;
} ShadingContext;

typedef struct MediumEntry {
    float4 att_color;
    f32 ior;
    f32 att_dist;
} MediumEntry;

typedef struct IorStack {
    MediumEntry entries[IOR_STACK_SIZE];
    u32 cur;
} IorStack;

inline void init_ior_stack(IorStack *stack, f32 initial_ior) {
    stack->cur = 0;
    stack->entries[0].ior = initial_ior;
    stack->entries[0].att_color = WHITE;
    stack->entries[0].att_dist = INF;
}

inline f32 current_ior(const IorStack *stack) { return stack->entries[stack->cur].ior; }

inline f32 target_ior(const IorStack *stack, f32 inside_ior, bool front_face) {
    if (front_face)
        return inside_ior;
    return (stack->cur == 0) ? AIR_IOR : stack->entries[stack->cur - 1].ior;
}

inline void update_ior_stack(IorStack *stack, f32 inside_ior, float4 att_color, f32 att_dist, bool front_face) {
    if (front_face) {
        if (stack->cur < IOR_STACK_SIZE - 1) {
            stack->cur++;
            stack->entries[stack->cur].ior = inside_ior;
            stack->entries[stack->cur].att_color = att_color;
            stack->entries[stack->cur].att_dist = att_dist;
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

// evaluates all parameters of a material at a surface hit point by sampling various textures
inline ShadingContext evaluate_material(const Material *mat, u32 mat_index, float2 uv, float4 geom_normal,
                                        float4 tangent, float4 bitangent, __global const TextureMeta *tex_meta,
                                        __global const u8 *tex_atlas, __global const UvTransformBlock *uv_transforms,
                                        bool sample_emission_and_ao) {
    ShadingContext ctx;

    ctx.base_color = mat->base_color;
    if (mat->diff_index != NO_TEXTURE) {
        float4 tex =
            sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->diff_index, uv, UV_SLOT_DIFF);
        ctx.base_color *= srgb_to_linear(tex);
    }

    if (sample_emission_and_ao) {
        ctx.emissive = mat->emissive;
        if (mat->emis_index != NO_TEXTURE) {
            float4 tex =
                sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->emis_index, uv, UV_SLOT_EMIS);
            ctx.emissive *= srgb_to_linear(tex);
        }
    } else {
        ctx.emissive = BLACK;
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
    if (sample_emission_and_ao && mat->occlusion_index != NO_TEXTURE) {
        float4 occ = sample_texture_uv(tex_meta, tex_atlas, uv_transforms, mat_index, mat->occlusion_index, uv,
                                       UV_SLOT_OCCLUSION);
        ctx.occlusion = occ.r; // R channel
    }

    ctx.specular = mat->specular;
    ctx.specular_color = mat->specular_color;
    ctx.ior = mat->ior;
    ctx.att_color = mat->att_color;
    ctx.att_dist = mat->att_dist;
    ctx.thickness = mat->thickness;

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

inline BsdfSample sample_ggx_reflection(float4 view, float4 h, float4 shading_normal, float4 geom_normal, f32 alpha,
                                        float4 reflectance, u32 event) {
    BsdfSample s;
    s.dir = safe_reflect(-view, h, geom_normal);
    f32 cos_l = fmax(0.0f, dot(s.dir, shading_normal));
    f32 g1_l = smith_g1_ggx(cos_l, alpha);
    s.throughput = reflectance * g1_l;
    s.event = event;
    return s;
}

inline BsdfSample sample_metallic_lobe(const ShadingContext *ctx, float4 shading_normal, float4 geom_normal,
                                       float4 view, float4 h, f32 alpha) {
    return sample_ggx_reflection(view, h, shading_normal, geom_normal, alpha,
                                 fresnel_schlick4(ctx->base_color, -view, h), BSDF_METALLIC);
}

inline BsdfSample sample_dielectric_lobe(const ShadingContext *ctx, float4 shading_normal, float4 geom_normal,
                                         float4 view, float4 h, f32 alpha, f32 ior_1, f32 ior_2, bool front_face,
                                         bool is_adjoint, IorStack *ior_stack) {
    float4 h_t = (dot(-view, h) > 0.0f) ? -h : h;
    bool tir;
    float4 refracted = refract(-view, h_t, ior_1, ior_2, &tir);
    if (tir)
        return sample_ggx_reflection(view, h_t, shading_normal, geom_normal, alpha, WHITE, BSDF_FRESNEL);

    bool has_volume = ctx->thickness > EPS && ctx->att_dist > EPS && ctx->att_dist < INF * 0.5f;
    bool transmitted = dot(refracted, geom_normal) < 0.0f;
    if (transmitted) {
        float4 med_att_color = has_volume ? ctx->att_color : WHITE;
        f32 med_att_dist = has_volume ? ctx->att_dist : INF;
        update_ior_stack(ior_stack, ctx->ior, med_att_color, med_att_dist, front_face);
    }

    BsdfSample s;
    s.dir = refracted;
    f32 cos_l = fmax(0.0f, fabs(dot(refracted, shading_normal)));
    f32 g1_l = smith_g1_ggx(cos_l, alpha);
    f32 adjoint_scale = (is_adjoint && transmitted) ? (ior_1 * ior_1) / fmax(ior_2 * ior_2, EPS) : 1.0f;
    f32 denom = ior_1 * dot(view, h_t) + ior_2 * dot(refracted, h_t);
    f32 jacobian_ok = (fabs(ior_1 - ior_2) < EPS || fabs(denom) > EPS) ? 1.0f : 0.0f;
    float4 tint = (has_volume || !front_face) ? WHITE : ctx->base_color;
    s.throughput = tint * (g1_l * adjoint_scale * jacobian_ok);
    s.event = BSDF_TRANSMIT;
    return s;
}

inline BsdfSample sample_diffuse_lobe(RngState *rng, const ShadingContext *ctx, float4 shading_normal,
                                      float4 geom_normal) {
    BsdfSample s;
    s.dir = sample_cosine_hemisphere(rng, shading_normal);
    if (dot(s.dir, geom_normal) <= 0.0f)
        s.dir = sample_cosine_hemisphere(rng, geom_normal);
    s.throughput = ctx->base_color;
    s.event = BSDF_DIFFUSE;
    return s;
}

inline BsdfSample sample_bsdf(RngState *rng, const ShadingContext *ctx, float4 shading_normal, float4 geom_normal,
                              float4 view, IorStack *ior_stack, bool front_face, bool is_adjoint) {
    bool allow_transmission = ctx->transmission > EPS;
    float4 h = ggx_sample_vndf(rng, shading_normal, geom_normal, view, ctx->roughness, allow_transmission);
    f32 alpha = ctx->roughness * ctx->roughness;

    if (random_float(rng) < ctx->metallic)
        return sample_metallic_lobe(ctx, shading_normal, geom_normal, view, h, alpha);

    f32 ior_1 = current_ior(ior_stack);
    f32 ior_2 = target_ior(ior_stack, ctx->ior, front_face);
    bool is_tir = false;
    f32 fr = fresnel_dielectric(ior_1, ior_2, -view, h, &is_tir);
    if (is_tir)
        return sample_ggx_reflection(view, h, shading_normal, geom_normal, alpha, WHITE, BSDF_FRESNEL);

    f32 fr_prob = clamp(ctx->specular * fr, 0.0f, 1.0f);
    float4 refl_tint = WHITE;
    if (front_face && ctx->specular > EPS &&
        (fabs(ctx->specular_color.x - 1.0f) > EPS || fabs(ctx->specular_color.y - 1.0f) > EPS ||
         fabs(ctx->specular_color.z - 1.0f) > EPS)) {
        f32 r = (ior_1 - ior_2) / (ior_1 + ior_2);
        float4 f0_diel = fmin((float4)(r * r, r * r, r * r, 0.0f) * ctx->specular_color, WHITE);
        float4 f_diel = ctx->specular * fresnel_schlick4(f0_diel, -view, h);
        fr_prob = clamp(fmax(f_diel.x, fmax(f_diel.y, f_diel.z)), 0.0f, 1.0f);
        refl_tint = (fr_prob > EPS) ? (f_diel / fr_prob) : BLACK;
    }

    f32 r_diel = random_float(rng);
    if (r_diel < fr_prob)
        return sample_ggx_reflection(view, h, shading_normal, geom_normal, alpha, refl_tint, BSDF_FRESNEL);

    f32 r_trans = (r_diel - fr_prob) / fmax(1.0f - fr_prob, EPS);
    if (r_trans < ctx->transmission)
        return sample_dielectric_lobe(ctx, shading_normal, geom_normal, view, h, alpha, ior_1, ior_2, front_face,
                                      is_adjoint, ior_stack);

    return sample_diffuse_lobe(rng, ctx, shading_normal, geom_normal);
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_SHADING_H
