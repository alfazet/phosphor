#include "common/bvh_node.h"
#include "common/camera.h"
#include "common/constants.h"
#include "common/material.h"
#include "common/random.h"
#include "common/texture_meta.h"
#include "common/triangle.h"
#include "common/typedefs.h"
#include "device/envmap.h"
#include "device/hit.h"
#include "device/light_sampling.h"
#include "device/ray_step.h"
#include "device/scene_buffers.h"
#include "device/shading.h"

// returns whether the reflection happened
static inline bool compute_specular_f0_and_weight(const ShadingContext *ctx, f32 curr_ior, f32 target_ior_val,
                                                  float4 *out_f0, f32 *out_weight) {
    bool has_metal_refl = ctx->metallic > EPS;
    bool has_diel_refl = (1.0f - ctx->metallic) > EPS && ctx->specular > EPS && fabs(curr_ior - target_ior_val) > EPS;
    if (!has_metal_refl && !has_diel_refl)
        return false;

    f32 ior_ratio = (curr_ior - target_ior_val) / (curr_ior + target_ior_val);
    f32 r0 = ior_ratio * ior_ratio;
    float4 f0_diel = fmin((float4)(r0, r0, r0, 0.0f) * ctx->specular_color, WHITE);

    if (has_metal_refl && has_diel_refl) {
        *out_f0 = ctx->metallic * ctx->base_color + (1.0f - ctx->metallic) * ctx->specular * f0_diel;
        *out_weight = 1.0f;
    } else if (has_metal_refl) {
        *out_f0 = ctx->base_color;
        *out_weight = ctx->metallic;
    } else {
        *out_f0 = f0_diel;
        *out_weight = (1.0f - ctx->metallic) * ctx->specular;
    }

    return true;
}

static inline float4 estimate_direct_specular(RngState *rng, float4 pos, const ShadingContext *ctx, float4 view,
                                              f32 curr_ior, f32 target_ior_val, u32 direct_samples, f32 ray_offset,
                                              LightSet lights, EmissiveGeometry emissive, MaterialAssets assets,
                                              SceneGeometry geom) {
    float4 spec_f0;
    f32 spec_weight;
    if (!compute_specular_f0_and_weight(ctx, curr_ior, target_ior_val, &spec_f0, &spec_weight))
        return BLACK;

    float4 specular_sum = BLACK;
    for (u32 d = 0; d < direct_samples; d++) {
        specular_sum += direct_lighting_specular(rng, pos, ctx->shading_normal, view, spec_f0, ctx->roughness,
                                                 ray_offset, lights, emissive, assets, geom);
    }

    return spec_weight * (specular_sum / (f32)direct_samples);
}

static inline float4 estimate_direct_diffuse(RngState *rng, float4 pos, const ShadingContext *ctx, u32 direct_samples,
                                             f32 ray_offset, LightSet lights, EmissiveGeometry emissive,
                                             MaterialAssets assets, SceneGeometry geom) {
    float4 diffuse_sum = BLACK;
    for (u32 d = 0; d < direct_samples; d++) {
        diffuse_sum += direct_lighting_diffuse(rng, pos, ctx->shading_normal, ctx->base_color, ray_offset, lights,
                                               emissive, assets, geom);
    }

    return diffuse_sum / (f32)direct_samples;
}

__kernel void trace_rays(
    // camera and image params
    const CameraParams camera, const u32 image_width, const u32 image_height, const u32 seed, const u32 direct_samples,
    const u32 max_bounces, const f32 ray_offset,

    // scene geometry
    __global const TriangleVertices *tri_verts, __global const TriangleNormals *tri_normals,
    __global const TriangleTangents *tri_tangents, __global const TriangleUvs *tri_uvs,
    __global const BvhNode *bvh_nodes, __global const u32 *tri_mat_index, const u32 n_triangles,

    // materials and textures
    __global const Material *materials, __global const UvTransformBlock *uv_transforms,
    __global const TextureMeta *tex_meta, __global const u8 *tex_atlas,

    // lights for direct illumination
    __global const Light *lights, const u32 n_lights, __global const f32 *lum_pref_sum, const f32 total_lum,
    const float4 scene_center, const f32 scene_radius,

    // emissive triangles
    __global const TriangleVertices *etri_verts, __global const TriangleNormals *etri_normals,
    __global const TriangleUvs *etri_uvs, __global const u32 *etri_mat_index, __global const f32 *etri_area_cdf,

    // envmap
    __global const f32 *envmap_data, const u32 envmap_width, const u32 envmap_height, const u32 has_envmap,

    // output
    __global float4 *hit_point_pos, __global float4 *hit_point_normal, __global float4 *hit_point_throughput,
    __global float4 *hit_point_albedo_occ, __global float4 *hit_point_direct, __global float4 *hit_point_emission,
    __global u8 *hit_point_valid) {

    u32 tid = get_global_id(0);
    u32 n_pixels = image_width * image_height;
    if (tid >= n_pixels)
        return;

    SceneGeometry geom = {bvh_nodes, tri_verts, tri_normals, tri_uvs, tri_mat_index};
    EmissiveGeometry emissive = {etri_verts, etri_normals, etri_uvs, etri_mat_index, etri_area_cdf};
    MaterialAssets assets = {materials, uv_transforms, tex_meta, tex_atlas};
    LightSet light_set = {lights, n_lights, lum_pref_sum, total_lum};

    u32 px = tid % image_width;
    u32 py = tid / image_width;
    RngState rng = pcg_seed(seed + tid);

    float4 origin, dir;
    make_ray(&camera, px, py, image_width, image_height, &rng, &origin, &dir);

    float4 position = ZERO;
    float4 normal = ZERO;
    float4 throughput = WHITE;
    float4 albedo_occ = BLACK;
    float4 direct = BLACK;
    float4 emission = BLACK;
    u8 hit_valid = 0;

    IorStack ior_stack;
    init_ior_stack(&ior_stack, AIR_IOR);

    for (i32 depth = 0; depth < max_bounces; depth++) {
        HitRecord rec;
        if (!scene_intersect(geom.bvh_nodes, geom.tri_verts, geom.tri_mat_index, origin, dir, EPS, INF, &rec)) {
            if (has_envmap)
                emission += throughput * sample_envmap(envmap_data, envmap_width, envmap_height, dir);
            break;
        }

        SurfaceHit surf_hit = build_surface_hit(&rec, origin, dir, geom.tri_verts, geom.tri_normals, geom.tri_uvs);
        Material mat = assets.materials[surf_hit.mat_index];

        f32 curr_ior = current_ior(&ior_stack);
        throughput *= volume_transmittance_step(&ior_stack, surf_hit.t);

        float4 tangent, bitangent;
        compute_hit_tbn(surf_hit.shading_normal, tri_tangents[surf_hit.tri_index], rec.u, rec.v, &tangent, &bitangent);

        ShadingContext ctx =
            evaluate_material(&mat, surf_hit.mat_index, surf_hit.uv, surf_hit.shading_normal, tangent, bitangent,
                              assets.tex_meta, assets.tex_atlas, assets.uv_transforms, true);
        emission += throughput * ctx.emissive;

        float4 view = -dir;
        f32 new_ior = target_ior(&ior_stack, ctx.ior, surf_hit.front_face);
        emission +=
            throughput * estimate_direct_specular(&rng, surf_hit.position, &ctx, view, curr_ior, new_ior,
                                                  direct_samples, ray_offset, light_set, emissive, assets, geom);

        BsdfSample bsdf =
            sample_bsdf(&rng, &ctx, ctx.shading_normal, surf_hit.normal, view, &ior_stack, surf_hit.front_face, true);

        if (bsdf.event == BSDF_DIFFUSE) {
            float4 diffuse_direct = estimate_direct_diffuse(&rng, surf_hit.position, &ctx, direct_samples, ray_offset,
                                                            light_set, emissive, assets, geom);
            position = surf_hit.position;
            normal = ctx.shading_normal;
            albedo_occ = (float4)(ctx.base_color.xyz, ctx.occlusion);
            direct = throughput * diffuse_direct;
            hit_valid = 1;
            break;
        }

        throughput *= bsdf.throughput;
        if (depth >= RR_MIN_RAY_DEPTH) {
            f32 inv_q = rr_inv_q(&rng, throughput);
            if (inv_q <= 0.0f)
                break;
            throughput *= inv_q;
        }

        origin = offset_ray_origin(surf_hit.position, bsdf.dir, surf_hit.normal, ray_offset);
        dir = bsdf.dir;
    }

    hit_point_emission[tid] = emission;
    hit_point_pos[tid] = position;
    hit_point_normal[tid] = normal;
    hit_point_throughput[tid] = throughput;
    hit_point_albedo_occ[tid] = albedo_occ;
    hit_point_direct[tid] = direct;
    hit_point_valid[tid] = hit_valid;
}
