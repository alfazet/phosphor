#include "host/parsers/material.hpp"
#include "common/constants.h"
#include "host/glm_bundle.hpp"
#include "host/parsers/texture.hpp"

#include <algorithm>
#include <assimp/material.h>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

static Material make_default_material() {
    Material mat{};
    mat.base_color = float4{{1.0f, 1.0f, 1.0f, 1.0f}};
    mat.emissive = float4{{0.0f, 0.0f, 0.0f, 0.0f}};
    mat.metallic = 0.0f;
    mat.roughness = 1.0f;
    mat.transmission = DEFAULT_TRANSMISSION;
    mat.specular = DEFAULT_SPECULAR;
    mat.specular_color = float4{{1.0f, 1.0f, 1.0f, 0.0f}};
    mat.ior = DEFAULT_IOR;

    mat.diff_index = NO_TEXTURE;
    mat.emis_index = NO_TEXTURE;
    mat.norm_index = NO_TEXTURE;
    mat.occlusion_index = NO_TEXTURE;
    mat.metal_rough_index = NO_TEXTURE;
    mat.transmission_index = NO_TEXTURE;

    mat.att_color = float4{{1.0f, 1.0f, 1.0f, 0.0f}};
    mat.att_dist = INF;
    mat.thickness = 0.0f;

    return mat;
}

static UvTransformBlock make_default_uv_transforms() {
    UvTransform identity{};
    identity.uv_offset = float2{{0.0f, 0.0f}};
    identity.uv_scale = float2{{1.0f, 1.0f}};
    identity.uv_rotation = 0.0f;

    UvTransformBlock block{};
    for (u32 i = 0; i < UV_SLOT_COUNT; i++)
        block.slots[i] = identity;

    return block;
}

static bool try_bind_texture(const aiScene *ai_scene, aiMaterial *ai_mat, aiTextureType type, const SceneData &scene,
                             u32 &out_index) {
    aiString path;
    if (ai_mat->GetTexture(type, 0, &path) != AI_SUCCESS)
        return false;

    std::string key = texture_key(ai_scene, path.C_Str(), scene.texture_dir);
    if (auto idx = find_texture(key, scene.textures)) {
        out_index = *idx;
        return true;
    }

    return false;
}

static void parse_uv_transforms(aiMaterial *ai_mat, UvTransformBlock &out_uv) {
    struct UvSlotMapping {
        aiTextureType type;
        u32 slot_index;
    };
    constexpr UvSlotMapping mappings[] = {
        {aiTextureType_DIFFUSE, UV_SLOT_DIFF},
        {aiTextureType_BASE_COLOR, UV_SLOT_DIFF},
        {aiTextureType_NORMALS, UV_SLOT_NORM},
        {aiTextureType_EMISSIVE, UV_SLOT_EMIS},
        {aiTextureType_METALNESS, UV_SLOT_METAL_ROUGH},
        {aiTextureType_DIFFUSE_ROUGHNESS, UV_SLOT_METAL_ROUGH},
        {aiTextureType_AMBIENT_OCCLUSION, UV_SLOT_OCCLUSION},
        {aiTextureType_TRANSMISSION, UV_SLOT_TRANSMISSION},
        {aiTextureType_UNKNOWN, UV_SLOT_DIFF},
    };

    for (const auto &m : mappings) {
        aiUVTransform ai_uv{};
        if (ai_mat->Get(AI_MATKEY_UVTRANSFORM(m.type, 0), ai_uv) == AI_SUCCESS) {
            UvTransform &transform = out_uv.slots[m.slot_index];
            transform.uv_offset = float2{{ai_uv.mTranslation.x, ai_uv.mTranslation.y}};
            transform.uv_scale = float2{{ai_uv.mScaling.x, ai_uv.mScaling.y}};
            transform.uv_rotation = ai_uv.mRotation;
        }
    }
}

static void parse_pbr_metallic_roughness(aiMaterial *ai_mat, Material &out, UvTransformBlock &out_uv) {
    parse_uv_transforms(ai_mat, out_uv);

    aiColor4D base_color(1.0f, 1.0f, 1.0f, 1.0f);
    if (ai_mat->Get(AI_MATKEY_BASE_COLOR, base_color) == AI_SUCCESS)
        out.base_color = float4{{base_color.r, base_color.g, base_color.b, base_color.a}};

    ai_mat->Get(AI_MATKEY_METALLIC_FACTOR, out.metallic);
    ai_mat->Get(AI_MATKEY_ROUGHNESS_FACTOR, out.roughness);

    aiColor3D emissive(0.0f, 0.0f, 0.0f);
    ai_mat->Get(AI_MATKEY_COLOR_EMISSIVE, emissive);
    f32 emissive_intensity = 1.0f;
    ai_mat->Get(AI_MATKEY_EMISSIVE_INTENSITY, emissive_intensity);
    vec3 emissive_vec = vec3(emissive.r, emissive.g, emissive.b) * emissive_intensity;
    out.emissive = vec3_to_float4(emissive_vec);
}

static void parse_khr_transmission(const aiScene *ai_scene, aiMaterial *ai_mat, const SceneData &scene, Material &out) {
    ai_mat->Get(AI_MATKEY_TRANSMISSION_FACTOR, out.transmission);
    try_bind_texture(ai_scene, ai_mat, aiTextureType_TRANSMISSION, scene, out.transmission_index);
}

static void parse_khr_ior(aiMaterial *ai_mat, Material &out) { ai_mat->Get(AI_MATKEY_REFRACTI, out.ior); }

static void parse_khr_specular(aiMaterial *ai_mat, const GltfSpecularOverride *override_spec, Material &out) {
    ai_mat->Get(AI_MATKEY_SPECULAR_FACTOR, out.specular);
    aiColor3D spec_color(1.0f, 1.0f, 1.0f);
    if (ai_mat->Get(AI_MATKEY_COLOR_SPECULAR, spec_color) == AI_SUCCESS)
        out.specular_color = float4{{spec_color.r, spec_color.g, spec_color.b, 0.0f}};

    // assimp omits AI_MATKEY_SPECULAR_FACTOR when specularFactor == 0 and specularColorFactor == [1,1,1].
    if (override_spec && override_spec->present) {
        out.specular = override_spec->specular;
        out.specular_color = vec3_to_float4(override_spec->specular_color);
    }

    out.specular = std::clamp(out.specular, 0.0f, 1.0f);
    out.specular_color.x = std::max(out.specular_color.x, 0.0f);
    out.specular_color.y = std::max(out.specular_color.y, 0.0f);
    out.specular_color.z = std::max(out.specular_color.z, 0.0f);
}

static void parse_khr_volume(aiMaterial *ai_mat, Material &out) {
    ai_mat->Get(AI_MATKEY_VOLUME_THICKNESS_FACTOR, out.thickness);
    ai_mat->Get(AI_MATKEY_VOLUME_ATTENUATION_DISTANCE, out.att_dist);

    aiColor3D att_color(1.0f, 1.0f, 1.0f);
    if (ai_mat->Get(AI_MATKEY_VOLUME_ATTENUATION_COLOR, att_color) == AI_SUCCESS)
        out.att_color = float4{{att_color.r, att_color.g, att_color.b, 1.0f}};
}

static void parse_material_textures(const aiScene *ai_scene, aiMaterial *ai_mat, const SceneData &scene,
                                    Material &out) {
    if (!try_bind_texture(ai_scene, ai_mat, aiTextureType_DIFFUSE, scene, out.diff_index))
        try_bind_texture(ai_scene, ai_mat, aiTextureType_BASE_COLOR, scene, out.diff_index);

    try_bind_texture(ai_scene, ai_mat, aiTextureType_EMISSIVE, scene, out.emis_index);
    try_bind_texture(ai_scene, ai_mat, aiTextureType_NORMALS, scene, out.norm_index);
    try_bind_texture(ai_scene, ai_mat, aiTextureType_AMBIENT_OCCLUSION, scene, out.occlusion_index);
    if (!try_bind_texture(ai_scene, ai_mat, aiTextureType_METALNESS, scene, out.metal_rough_index))
        try_bind_texture(ai_scene, ai_mat, aiTextureType_DIFFUSE_ROUGHNESS, scene, out.metal_rough_index);
}

u32 parse_material(const aiScene *scene, aiMesh *mesh, const std::vector<GltfSpecularOverride> &specular_overrides,
                   SceneData &out_scene, MaterialCache &cache, std::optional<vec3> &emissive_out) {
    const bool valid_mat = mesh->mMaterialIndex < scene->mNumMaterials;
    const u32 cache_key = valid_mat ? mesh->mMaterialIndex : std::numeric_limits<u32>::max();
    if (auto it = cache.find(cache_key); it != cache.end()) {
        emissive_out = it->second.emissive;
        return it->second.index;
    }

    Material mat = make_default_material();
    UvTransformBlock uv = make_default_uv_transforms();
    emissive_out = std::nullopt;
    if (valid_mat) {
        aiMaterial *ai_mat = scene->mMaterials[mesh->mMaterialIndex];
        const GltfSpecularOverride *override_spec =
            (mesh->mMaterialIndex < specular_overrides.size()) ? &specular_overrides[mesh->mMaterialIndex] : nullptr;
        parse_pbr_metallic_roughness(ai_mat, mat, uv);
        parse_khr_transmission(scene, ai_mat, out_scene, mat);
        parse_khr_ior(ai_mat, mat);
        parse_khr_specular(ai_mat, override_spec, mat);
        parse_khr_volume(ai_mat, mat);
        parse_material_textures(scene, ai_mat, out_scene, mat);

        vec3 emissive_vec(mat.emissive.x, mat.emissive.y, mat.emissive.z);
        if (glm::any(glm::greaterThan(emissive_vec, vec3(EPS))))
            emissive_out = emissive_vec;
    }

    u32 idx = static_cast<u32>(out_scene.materials.size());
    out_scene.materials.push_back(mat);
    out_scene.uv_transforms.push_back(uv);
    cache[cache_key] = {idx, emissive_out};

    return idx;
}
