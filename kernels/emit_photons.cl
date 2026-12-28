#include "common/constants.h"
#include "common/material.h"
#include "common/random.h"
#include "common/texture_meta.h"
#include "common/triangle.h"
#include "common/typedefs.h"
#include "device/encoding.h"
#include "device/hit.h"
#include "device/light_sampling.h"
#include "device/ray_step.h"
#include "device/scene_buffers.h"
#include "device/shading.h"

static inline bool record_photon_hit(float4 position, float4 power, float4 dir, u32 max_photons,
                                     __global float4 *photon_pos, __global u32 *photon_power, __global u32 *photon_dir,
                                     __global u32 *n_photons) {
    u32 idx = atomic_inc(n_photons);
    if (idx >= max_photons)
        return false;
    photon_pos[idx] = position;
    photon_power[idx] = encode_rgbe(power);
    photon_dir[idx] = encode_oct(dir);

    return true;
}

__kernel void emit_photons(
    // light sources
    __global const Light *lights, const u32 n_lights, const u32 max_photons, const u32 offset,
    const u32 photons_to_emit, const u32 max_photon_bounces, const u32 seed, const f32 ray_offset,

    // scene geometry
    __global const BvhNode *tree, __global const TriangleVertices *tri_verts,
    __global const TriangleNormals *tri_normals, __global const TriangleTangents *tri_tangents,
    __global const TriangleUvs *tri_uvs, __global const u32 *tri_mat_index, const u32 n_tris,

    // emissive triangles
    __global const TriangleVertices *etri_verts, __global const TriangleNormals *etri_normals,
    __global const TriangleUvs *etri_uvs, __global const u32 *etri_mat_index, __global const f32 *etri_area_cdf,

    // materials, textures and lighting params
    __global const Material *materials, __global const UvTransformBlock *uv_transforms,
    __global const TextureMeta *tex_meta, __global const u8 *tex_atlas, __global const f32 *lum_pref_sum,
    const f32 total_lum, const float4 scene_center, const f32 scene_radius,

    // output
    __global float4 *photon_pos, __global u32 *photon_power, __global u32 *photon_dir, __global u32 *n_photons) {

    u32 tid = get_global_id(0) + offset;
    if (tid - offset >= photons_to_emit)
        return;
    RngState rng = pcg_seed((seed ^ 0x9e3779b9u) + tid);

    SceneGeometry geom = {tree, tri_verts, tri_normals, tri_uvs, tri_mat_index};
    EmissiveGeometry emissive = {etri_verts, etri_normals, etri_uvs, etri_mat_index, etri_area_cdf};
    MaterialAssets assets = {materials, uv_transforms, tex_meta, tex_atlas};
    LightSet light_set = {lights, n_lights, lum_pref_sum, total_lum};

    float4 origin, dir, power;
    sample_light(&rng, light_set, scene_center, scene_radius, emissive, assets, &origin, &dir, &power);

    IorStack ior_stack;
    init_ior_stack(&ior_stack, AIR_IOR);

    float4 throughput = WHITE;

    for (u32 depth = 0; depth < max_photon_bounces; depth++) {
        HitRecord rec;
        if (!scene_intersect(geom.bvh_nodes, geom.tri_verts, geom.tri_mat_index, origin, dir, EPS, INF, &rec))
            return; // photon escaped the scene

        SurfaceHit surf_hit = build_surface_hit(&rec, origin, dir, geom.tri_verts, geom.tri_normals, geom.tri_uvs);
        Material mat = assets.materials[surf_hit.mat_index];

        float4 vol_trans = volume_transmittance_step(&ior_stack, surf_hit.t);
        power *= vol_trans;
        throughput *= vol_trans;

        float4 tangent, bitangent;
        compute_hit_tbn(surf_hit.shading_normal, tri_tangents[surf_hit.tri_index], rec.u, rec.v, &tangent, &bitangent);

        ShadingContext ctx =
            evaluate_material(&mat, surf_hit.mat_index, surf_hit.uv, surf_hit.shading_normal, tangent, bitangent,
                              assets.tex_meta, assets.tex_atlas, assets.uv_transforms, false);

        if (depth >= RR_MIN_PHOTON_DEPTH) {
            f32 inv_q = rr_inv_q(&rng, throughput);
            if (inv_q <= 0.0f)
                return;
            throughput *= inv_q;
            power *= inv_q;
        }

        float4 view = -dir;
        BsdfSample bsdf =
            sample_bsdf(&rng, &ctx, ctx.shading_normal, surf_hit.normal, view, &ior_stack, surf_hit.front_face, false);

        if (depth >= 1 && bsdf.event == BSDF_DIFFUSE && dot(dir, surf_hit.normal) < 0.0f &&
            dot(dir, ctx.shading_normal) < 0.0f) {
            if (!record_photon_hit(surf_hit.position, power, dir, max_photons, photon_pos, photon_power, photon_dir,
                                   n_photons))
                return;
        }

        power *= bsdf.throughput;
        throughput *= bsdf.throughput;
        origin = offset_ray_origin(surf_hit.position, bsdf.dir, surf_hit.normal, ray_offset);
        dir = bsdf.dir;
    }
}
