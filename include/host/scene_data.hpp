#ifndef PHOSPHOR_SCENE_DATA_HPP
#define PHOSPHOR_SCENE_DATA_HPP

#include "common/material.h"
#include "common/triangle.h"
#include "common/typedefs.h"
#include "host/camera.hpp"
#include "host/light.hpp"
#include "host/parsers/texture.hpp"

#include <optional>
#include <string>
#include <vector>

struct SceneData {
    std::vector<Triangle> triangles;
    std::vector<Triangle> emissive_triangles;
    std::vector<f32> emissive_area_cdf;
    std::vector<Material> materials;
    std::vector<UvTransformBlock> uv_transforms;
    std::vector<Light> lights;
    std::vector<f32> lum_pref_sum;
    std::vector<Camera> cameras;
    std::vector<Texture> textures;
    std::string texture_dir;
    std::optional<u32> chosen_camera{};

    bool is_empty() const;

    bool has_camera() const;

    Camera &get_camera();

    void build_lum_pref_sum();
};

#endif // PHOSPHOR_SCENE_DATA_HPP
