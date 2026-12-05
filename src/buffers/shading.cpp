#include "buffers/shading.hpp"
#include "buffers/utils.hpp"
#include "common/bounding_box.h"
#include "common/texture_meta.h"
#include "host/glm_bundle.hpp"
#include "host/logger.hpp"

static void pack_and_upload_textures(ClContext &ctx, const SceneData &scene, cl::Buffer &out_meta,
                                     cl::Buffer &out_atlas) {
    u32 n_textures = static_cast<u32>(scene.textures.size());
    std::vector<TextureMeta> tex_meta_vec(n_textures);
    std::vector<u8> atlas;

    for (u32 i = 0; i < n_textures; i++) {
        const auto &tex = scene.textures[i];
        TextureMeta m{};
        m.atlas_offset = static_cast<u32>(atlas.size());
        m.width = tex.width;
        m.height = tex.height;
        m.channels = 3;
        tex_meta_vec[i] = m;
        atlas.insert(atlas.end(), tex.pixels.begin(), tex.pixels.end());
    }
    if (atlas.empty())
        atlas.push_back(0);
    if (tex_meta_vec.empty())
        tex_meta_vec.push_back(TextureMeta{});

    out_meta = copy_vector_to_device(ctx, tex_meta_vec);
    out_atlas = copy_vector_to_device(ctx, atlas);
}

static void compute_scene_bounding_sphere(const BoundingBox &scene_bbox, float4 &out_center, f32 &out_radius) {
    vec3 bbox_min(scene_bbox.min.x, scene_bbox.min.y, scene_bbox.min.z);
    vec3 bbox_max(scene_bbox.max.x, scene_bbox.max.y, scene_bbox.max.z);
    vec3 center = 0.5f * (bbox_min + bbox_max);
    out_center = vec3_to_float4(center);

    const vec3 corners[8] = {
        {scene_bbox.min.x, scene_bbox.min.y, scene_bbox.min.z}, {scene_bbox.max.x, scene_bbox.min.y, scene_bbox.min.z},
        {scene_bbox.min.x, scene_bbox.max.y, scene_bbox.min.z}, {scene_bbox.min.x, scene_bbox.min.y, scene_bbox.max.z},
        {scene_bbox.max.x, scene_bbox.max.y, scene_bbox.min.z}, {scene_bbox.min.x, scene_bbox.max.y, scene_bbox.max.z},
        {scene_bbox.max.x, scene_bbox.min.y, scene_bbox.max.z}, {scene_bbox.max.x, scene_bbox.max.y, scene_bbox.max.z},
    };
    f32 radius = 0.0f;
    for (const auto &corner : corners)
        radius = glm::max(radius, glm::length(corner - center));
    out_radius = radius;
}

static void upload_envmap(ClContext &ctx, const SceneData &scene, ShadingBuffers &out) {
    if (scene.envmap.loaded) {
        out.has_envmap = 1;
        out.envmap_width = scene.envmap.width;
        out.envmap_height = scene.envmap.height;
        out.d_envmap_data =
            copy_to_dev_buf(ctx, scene.envmap.pixels.data(), 3 * out.envmap_width * out.envmap_height, sizeof(f32));
    } else {
        out.has_envmap = 0;
        out.envmap_width = 0;
        out.envmap_height = 0;
        out.d_envmap_data = copy_to_dev_buf(ctx, nullptr, 0, sizeof(u8));
    }
}

void ShadingBuffers::upload(ClContext &ctx, const SceneData &scene, const BoundingBox &scene_bbox) {
    this->n_materials = static_cast<u32>(scene.materials.size());
    this->n_lights = static_cast<u32>(scene.lights.size());
    this->n_textures = static_cast<u32>(scene.textures.size());

    this->d_materials = copy_vector_to_device(ctx, scene.materials);
    this->d_uv_transforms = copy_vector_to_device(ctx, scene.uv_transforms);
    this->d_lights = copy_vector_to_device(ctx, scene.lights);

    const std::vector<f32> &lum_pref_sum = scene.lum_pref_sum;
    this->d_lum_pref_sum = copy_vector_to_device(ctx, lum_pref_sum);
    this->total_lum = lum_pref_sum.empty() ? 0.0f : lum_pref_sum.back();

    pack_and_upload_textures(ctx, scene, this->d_tex_meta, this->d_tex_atlas);
    compute_scene_bounding_sphere(scene_bbox, this->scene_center, this->scene_radius);
    upload_envmap(ctx, scene, *this);

    LOG_INFO("shading data uploaded: {} materials, {} lights, {} textures", n_materials, n_lights, n_textures);
}
