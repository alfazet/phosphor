#ifndef PHOSPHOR_TEXTURE_PARSER_HPP
#define PHOSPHOR_TEXTURE_PARSER_HPP

#include "common/typedefs.h"

#include <assimp/material.h>
#include <assimp/scene.h>

#include <optional>
#include <string>
#include <vector>

struct Texture {
    u32 width = 0;
    u32 height = 0;
    u32 channels = 3;
    std::string name;
    std::vector<u8> pixels;
};

struct SceneData;

std::string texture_key(const aiScene *aiscene, const char *raw_path, const std::string &directory);

std::optional<u32> find_texture(const std::string &name, const std::vector<Texture> &textures);

void parse_textures(const aiScene *scene, SceneData &out_scene, const char *dir);

#endif // PHOSPHOR_TEXTURE_PARSER_HPP
