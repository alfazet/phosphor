#ifndef PHOSPHOR_MATERIAL_PARSER_HPP
#define PHOSPHOR_MATERIAL_PARSER_HPP

#include "host/glm_bundle.hpp"
#include "host/scene_data.hpp"
#include "host/parsers/utils.hpp"

#include <assimp/mesh.h>
#include <assimp/scene.h>
#include <optional>
#include <unordered_map>
#include <vector>

using MaterialCache = std::unordered_map<u32, CachedMaterial>;

std::vector<GltfSpecularOverride> read_gltf_specular_overrides(const char *file_name);

u32 parse_material(const aiScene *scene, aiMesh *mesh, const std::vector<GltfSpecularOverride> &specular_overrides,
                   SceneData &out_scene, MaterialCache &cache, std::optional<vec3> &emissive_out);

#endif // PHOSPHOR_MATERIAL_PARSER_HPP
