#ifndef PHOSPHOR_PARSER_UTILS_HPP
#define PHOSPHOR_PARSER_UTILS_HPP

#include "host/scene_data.hpp"

struct CachedMaterial {
    u32 index;
    std::optional<vec3> emissive;
};

struct GltfSpecularOverride {
    bool present = false;
    f32 specular = 1.0f;
    vec3 specular_color = vec3(1.0f);
};

struct JsonCursor {
    std::string_view src;
    usize pos = 0;

    void skip_ws();

    bool consume(char ch);

    bool parse_string(std::string &out);

    bool parse_number(f32 &out);

    bool skip_value();
};

std::string read_gltf_json_chunk(const char *file_name);

bool parse_specular_ext(JsonCursor &cur, GltfSpecularOverride &out);

bool parse_material_obj(JsonCursor &cur, GltfSpecularOverride &out);

std::vector<GltfSpecularOverride> read_gltf_specular_overrides(const char *file_name);

#endif // PHOSPHOR_PARSER_UTILS_HPP
