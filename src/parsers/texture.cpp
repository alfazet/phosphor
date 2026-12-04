#include "host/parsers/texture.hpp"
#include "host/logger.hpp"
#include "host/scene_data.hpp"

#include "stb_image.h"

#include <assimp/material.h>
#include <assimp/scene.h>
#include <filesystem>

static std::filesystem::path resolve_texture_path(const char *raw_path, const std::string &directory) {
    std::filesystem::path p(raw_path);
    return p.is_absolute() ? p : (std::filesystem::path(directory) / p);
}

std::string texture_key(const aiScene *aiscene, const char *raw_path, const std::string &directory) {
    if (aiscene && aiscene->GetEmbeddedTexture(raw_path))
        return std::string(raw_path);
    std::filesystem::path combined = resolve_texture_path(raw_path, directory);
    std::error_code ec;
    std::filesystem::path canonical = std::filesystem::weakly_canonical(combined, ec);
    if (!ec)
        return canonical.generic_string();
    return combined.lexically_normal().generic_string();
}

std::optional<u32> find_texture(const std::string &name, const std::vector<Texture> &textures) {
    for (u32 i = 0; i < textures.size(); i++) {
        if (textures[i].name == name)
            return i;
    }

    return std::nullopt;
}

static std::vector<u8> take_stbi_rgb_pixels(u8 *raw, i32 w, i32 h) {
    std::vector<u8> pixels(raw, raw + (static_cast<usize>(w) * h * 3));
    stbi_image_free(raw);
    return pixels;
}

static bool load_embedded_texture(const aiTexture *embedded_tex, const char *raw_path, Texture &out) {
    i32 w = 0, h = 0, c = 0;
    if (embedded_tex->mHeight == 0) {
        const u8 *buf = reinterpret_cast<const u8 *>(embedded_tex->pcData);
        u8 *raw = stbi_load_from_memory(buf, static_cast<i32>(embedded_tex->mWidth), &w, &h, &c, 3);
        if (!raw) {
            LOG_ERROR("failed to decode embedded texture {}", raw_path);
            return false;
        }
        out.pixels = take_stbi_rgb_pixels(raw, w, h);
    } else {
        w = static_cast<i32>(embedded_tex->mWidth);
        h = static_cast<i32>(embedded_tex->mHeight);
        out.pixels.resize(static_cast<usize>(w) * h * 3);
        const aiTexel *texels = embedded_tex->pcData;
        for (i32 i = 0; i < w * h; i++) {
            out.pixels[i * 3 + 0] = texels[i].r;
            out.pixels[i * 3 + 1] = texels[i].g;
            out.pixels[i * 3 + 2] = texels[i].b;
        }
    }

    out.width = static_cast<u32>(w);
    out.height = static_cast<u32>(h);
    out.channels = 3;
    return true;
}

static bool load_external_texture(const char *raw_path, const char *directory, Texture &out) {
    std::string full_path = resolve_texture_path(raw_path, directory).string();
    i32 w = 0, h = 0, c = 0;
    u8 *raw = stbi_load(full_path.c_str(), &w, &h, &c, 3);
    if (!raw) {
        LOG_ERROR("failed to load texture from {}", full_path);
        return false;
    }

    out.width = static_cast<u32>(w);
    out.height = static_cast<u32>(h);
    out.channels = 3;
    out.pixels = take_stbi_rgb_pixels(raw, w, h);
    return true;
}

static void load_texture(const aiScene *aiscene, aiMaterial *mat, aiTextureType type, const char *directory,
                         SceneData &out_scene) {
    aiString path;
    if (mat->GetTexture(type, 0, &path) != AI_SUCCESS)
        return;

    std::string name = texture_key(aiscene, path.C_Str(), directory);
    if (find_texture(name, out_scene.textures).has_value())
        return;

    LOG_INFO("loading texture from {} of type {}", path.C_Str(), aiTextureTypeToString(type));

    Texture t;
    t.name = std::move(name);
    const aiTexture *embedded_tex = aiscene->GetEmbeddedTexture(path.C_Str());
    bool loaded = embedded_tex ? load_embedded_texture(embedded_tex, path.C_Str(), t)
                               : load_external_texture(path.C_Str(), directory, t);
    if (loaded)
        out_scene.textures.push_back(std::move(t));
}

void parse_textures(const aiScene *aiscene, SceneData &out_scene, const char *directory) {
    constexpr aiTextureType texture_types[] = {
        aiTextureType_DIFFUSE,           aiTextureType_BASE_COLOR,   aiTextureType_EMISSIVE,
        aiTextureType_NORMALS,           aiTextureType_AMBIENT_OCCLUSION, aiTextureType_METALNESS,
        aiTextureType_DIFFUSE_ROUGHNESS, aiTextureType_TRANSMISSION,
    };

    for (u32 i = 0; i < aiscene->mNumMaterials; i++) {
        aiMaterial *mat = aiscene->mMaterials[i];
        for (aiTextureType type : texture_types)
            load_texture(aiscene, mat, type, directory, out_scene);
    }
}
