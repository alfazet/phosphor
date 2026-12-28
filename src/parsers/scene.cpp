#include "host/parsers/scene.hpp"
#include "common/constants.h"
#include "host/glm_bundle.hpp"
#include "host/light.hpp"
#include "host/logger.hpp"
#include "host/parsers/material.hpp"
#include "host/parsers/texture.hpp"

#include <algorithm>
#include <array>
#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <unordered_map>
#include <unordered_set>

struct QuantizedPos {
    int64_t x, y, z;
    bool operator==(const QuantizedPos &o) const { return x == o.x && y == o.y && z == o.z; }
};

struct QuantizedPosHash {
    usize operator()(const QuantizedPos &k) const {
        u64 h = static_cast<u64>(k.x) * 73856093ull;
        h ^= static_cast<u64>(k.y) * 19349663ull;
        h ^= static_cast<u64>(k.z) * 83492791ull;
        return static_cast<usize>(h);
    }
};

static inline mat4 mat4_assimp_to_glm(const aiMatrix4x4 &from) {
    mat4 to;
    to[0][0] = from.a1;
    to[1][0] = from.a2;
    to[2][0] = from.a3;
    to[3][0] = from.a4;
    to[0][1] = from.b1;
    to[1][1] = from.b2;
    to[2][1] = from.b3;
    to[3][1] = from.b4;
    to[0][2] = from.c1;
    to[1][2] = from.c2;
    to[2][2] = from.c3;
    to[3][2] = from.c4;
    to[0][3] = from.d1;
    to[1][3] = from.d2;
    to[2][3] = from.d3;
    to[3][3] = from.d4;

    return to;
}

static vec3 resolve_fallback_tangent(const mat3 &tangent_matrix) {
    vec3 raw = tangent_matrix * vec3(1.0f, 0.0f, 0.0f);
    return (glm::length(raw) > EPS) ? glm::normalize(raw) : vec3(1.0f, 0.0f, 0.0f);
}

static std::array<vec3, 3> compute_face_normals(const aiMesh *ai_mesh, const aiFace &face, const mat3 &normal_matrix,
                                                const vec3 &p0, const vec3 &p1, const vec3 &p2) {
    if (!ai_mesh->HasNormals()) {
        vec3 face_normal = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        return {face_normal, face_normal, face_normal};
    }

    std::array<vec3, 3> normals{};
    for (u32 k = 0; k < 3; k++) {
        aiVector3D an = ai_mesh->mNormals[face.mIndices[k]];
        normals[k] = glm::normalize(normal_matrix * vec3(an.x, an.y, an.z));
    }

    return normals;
}

static std::array<float4, 3> compute_face_tangents(const aiMesh *ai_mesh, const aiFace &face,
                                                   const mat3 &tangent_matrix, const std::array<vec3, 3> &pos,
                                                   const std::array<vec2, 3> &uv, const std::array<vec3, 3> &normals) {
    if (ai_mesh->mTangents) {
        std::array<float4, 3> tangents{};
        for (u32 k = 0; k < 3; k++) {
            u32 v_idx = face.mIndices[k];
            aiVector3D at = ai_mesh->mTangents[v_idx];
            vec3 raw_t = tangent_matrix * vec3(at.x, at.y, at.z);
            vec3 t = (glm::length(raw_t) > EPS) ? glm::normalize(raw_t) : resolve_fallback_tangent(tangent_matrix);
            f32 sign = 1.0f;
            if (ai_mesh->mBitangents) {
                aiVector3D ab = ai_mesh->mBitangents[v_idx];
                vec3 raw_b = tangent_matrix * vec3(ab.x, ab.y, ab.z);
                if (glm::length(raw_b) > EPS)
                    sign = (glm::dot(glm::cross(normals[k], t), raw_b) < 0.0f) ? -1.0f : 1.0f;
            }
            tangents[k] = float4{{t.x, t.y, t.z, sign}};
        }
        return tangents;
    }

    vec3 edge1 = pos[1] - pos[0], edge2 = pos[2] - pos[0];
    vec2 duv1 = uv[1] - uv[0], duv2 = uv[2] - uv[0];
    f32 det = duv1.x * duv2.y - duv2.x * duv1.y;
    vec3 face_tangent = resolve_fallback_tangent(tangent_matrix);
    f32 sign = 1.0f;
    if (glm::abs(det) >= EPS) {
        f32 inv_det = 1.0f / det;
        vec3 raw_t = inv_det * (duv2.y * edge1 - duv1.y * edge2);
        vec3 raw_b = inv_det * (-duv2.x * edge1 + duv1.x * edge2);
        if (glm::length(raw_t) > EPS) {
            face_tangent = glm::normalize(raw_t);
            if (glm::length(raw_b) > EPS)
                sign = (glm::dot(glm::cross(normals[0], face_tangent), raw_b) < 0.0f) ? -1.0f : 1.0f;
        }
    }

    float4 packed{{face_tangent.x, face_tangent.y, face_tangent.z, sign}};
    return {packed, packed, packed};
}

static void append_mesh_triangles(aiMesh *ai_mesh, u32 mat_index, const mat4 &global_transform, SceneData &out_scene) {
    mat3 normal_matrix = glm::transpose(glm::inverse(mat3(global_transform)));
    mat3 tangent_matrix = mat3(global_transform);

    for (u32 f = 0; f < ai_mesh->mNumFaces; f++) {
        aiFace face = ai_mesh->mFaces[f];
        if (face.mNumIndices != 3)
            continue;

        std::array<vec3, 3> pos{};
        std::array<vec2, 3> uv{};
        for (u32 k = 0; k < 3; k++) {
            u32 v_idx = face.mIndices[k];
            aiVector3D v = ai_mesh->mVertices[v_idx];
            pos[k] = vec3(global_transform * vec4(v.x, v.y, v.z, 1.0f));
            if (ai_mesh->mTextureCoords[0]) {
                aiVector3D tc = ai_mesh->mTextureCoords[0][v_idx];
                uv[k] = vec2(tc.x, tc.y);
            }
        }

        auto normals = compute_face_normals(ai_mesh, face, normal_matrix, pos[0], pos[1], pos[2]);
        auto tangents = compute_face_tangents(ai_mesh, face, tangent_matrix, pos, uv, normals);

        Triangle tri{};
        tri.v0 = vec3_to_float4(pos[0]);
        tri.v1 = vec3_to_float4(pos[1]);
        tri.v2 = vec3_to_float4(pos[2]);
        tri.n0 = vec3_to_float4(normals[0]);
        tri.n1 = vec3_to_float4(normals[1]);
        tri.n2 = vec3_to_float4(normals[2]);
        tri.t0 = tangents[0];
        tri.t1 = tangents[1];
        tri.t2 = tangents[2];
        tri.uv0 = vec2_to_float2(uv[0]);
        tri.uv1 = vec2_to_float2(uv[1]);
        tri.uv2 = vec2_to_float2(uv[2]);
        tri.mat_index = mat_index;
        out_scene.triangles.push_back(tri);
    }
}

static void register_emissive_mesh(u32 mat_index, const vec3 &emissive, u32 triangle_start, u32 triangle_count,
                                   SceneData &out_scene) {
    u32 emissive_triangles_start = static_cast<u32>(out_scene.emissive_triangles.size());
    const Material &m = out_scene.materials[mat_index];
    f32 total_area = 0.0f;

    for (u32 j = triangle_start; j < triangle_start + triangle_count; j++) {
        const Triangle &tri = out_scene.triangles[j];
        out_scene.emissive_triangles.push_back(tri);
        vec3 e1(tri.v1.x - tri.v0.x, tri.v1.y - tri.v0.y, tri.v1.z - tri.v0.z);
        vec3 e2(tri.v2.x - tri.v0.x, tri.v2.y - tri.v0.y, tri.v2.z - tri.v0.z);
        total_area += 0.5f * glm::length(glm::cross(e1, e2));
        out_scene.emissive_area_cdf.push_back(total_area);
    }

    vec3 emissive_power = PI * emissive * total_area;
    out_scene.lights.push_back(
        make_textured_light(m.emis_index, emissive_triangles_start, triangle_count, emissive_power, total_area));
}

// see the next function for explanation
static std::optional<double> compute_closed_mesh_depth(const std::vector<Triangle> &triangles, u32 start, u32 count) {
    if (count == 0)
        return std::nullopt;

    glm::dvec3 bmin(std::numeric_limits<double>::infinity());
    glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
    for (u32 i = start; i < start + count; i++) {
        const Triangle &tri = triangles[i];
        const float4 verts[3] = {tri.v0, tri.v1, tri.v2};
        for (const float4 &v : verts) {
            glm::dvec3 p(v.x, v.y, v.z);
            bmin = glm::min(bmin, p);
            bmax = glm::max(bmax, p);
        }
    }
    double diag = glm::length(bmax - bmin);
    double quant = std::max(diag * 1e-7, 1e-12);

    std::unordered_map<QuantizedPos, u32, QuantizedPosHash> weld_map;
    weld_map.reserve(count);
    auto weld = [&](const float4 &v) -> u32 {
        QuantizedPos key{
            static_cast<int64_t>(std::llround(static_cast<double>(v.x) / quant)),
            static_cast<int64_t>(std::llround(static_cast<double>(v.y) / quant)),
            static_cast<int64_t>(std::llround(static_cast<double>(v.z) / quant)),
        };
        auto [it, inserted] = weld_map.emplace(key, static_cast<u32>(weld_map.size()));
        return it->second;
    };

    std::unordered_set<u64> directed_edges;
    directed_edges.reserve(static_cast<usize>(count) * 3);
    auto pack_edge = [](u32 a, u32 b) -> u64 { return (static_cast<u64>(a) << 32) | static_cast<u64>(b); };

    glm::dvec3 center(0.0);
    u32 non_degen = 0;
    for (u32 i = start; i < start + count; i++) {
        const Triangle &tri = triangles[i];
        u32 a = weld(tri.v0);
        u32 b = weld(tri.v1);
        u32 c = weld(tri.v2);
        if (a == b || b == c || c == a)
            continue;
        if (!directed_edges.insert(pack_edge(a, b)).second || !directed_edges.insert(pack_edge(b, c)).second ||
            !directed_edges.insert(pack_edge(c, a)).second)
            return std::nullopt;
        center += glm::dvec3(tri.v0.x, tri.v0.y, tri.v0.z) + glm::dvec3(tri.v1.x, tri.v1.y, tri.v1.z) +
                  glm::dvec3(tri.v2.x, tri.v2.y, tri.v2.z);
        non_degen++;
    }
    if (non_degen == 0)
        return std::nullopt;

    for (u64 e : directed_edges) {
        u32 a = static_cast<u32>(e >> 32);
        u32 b = static_cast<u32>(e & 0xFFFFFFFFull);
        if (!directed_edges.contains(pack_edge(b, a)))
            return std::nullopt;
    }

    center /= static_cast<double>(non_degen) * 3.0;
    double area = 0.0;
    double signed_vol = 0.0;
    for (u32 i = start; i < start + count; i++) {
        const Triangle &tri = triangles[i];
        glm::dvec3 p0(tri.v0.x, tri.v0.y, tri.v0.z);
        glm::dvec3 p1(tri.v1.x, tri.v1.y, tri.v1.z);
        glm::dvec3 p2(tri.v2.x, tri.v2.y, tri.v2.z);
        glm::dvec3 cr = glm::cross(p1 - p0, p2 - p0);
        area += 0.5 * glm::length(cr);
        signed_vol += glm::dot(p0 - center, cr) / 6.0;
    }
    if (area <= 1e-30 || std::abs(signed_vol) <= 1e-30)
        return std::nullopt;

    return 2.0 * std::abs(signed_vol) / area;
}

// random vibecoded hack to deal with format quirks
// for a closed and consistently oriented mesh, computes the thickness of a dielectric pane so gtlf's base color can be
// converted into a Beer-Lambert homogeneous absorbing medium
//
// garbage slop code but at this point I don't care, as long as it makes SSIM go up
static u32 apply_glass_volume_from_tint(u32 mat_index, u32 triangle_start, u32 triangle_count, SceneData &out_scene) {
    const Material &orig = out_scene.materials[mat_index];
    bool is_transmissive = orig.transmission > EPS || orig.transmission_index != NO_TEXTURE;
    if (!is_transmissive || orig.diff_index != NO_TEXTURE)
        return mat_index;

    glm::dvec3 tint(std::clamp(orig.base_color.x, 1e-4f, 1.0f), std::clamp(orig.base_color.y, 1e-4f, 1.0f),
                    std::clamp(orig.base_color.z, 1e-4f, 1.0f));
    bool has_tint = tint.x < 0.999 || tint.y < 0.999 || tint.z < 0.999;
    if (!has_tint)
        return mat_index;

    auto depth_opt = compute_closed_mesh_depth(out_scene.triangles, triangle_start, triangle_count);
    if (!depth_opt.has_value())
        return mat_index;

    double depth = *depth_opt;
    Material mat = orig;
    bool has_vol = orig.thickness > EPS && orig.att_dist > EPS && orig.att_dist < INF * 0.5f;
    if (has_vol) {
        glm::dvec3 sig = -glm::log(tint) / depth;
        glm::dvec3 vol_col(std::clamp(orig.att_color.x, 1e-4f, 1.0f), std::clamp(orig.att_color.y, 1e-4f, 1.0f),
                           std::clamp(orig.att_color.z, 1e-4f, 1.0f));
        sig += -glm::log(vol_col) / static_cast<double>(orig.att_dist);
        double max_sig = std::max({sig.x, sig.y, sig.z});
        if (max_sig > EPS) {
            double att_dist = 1.0 / max_sig;
            mat.att_dist = static_cast<f32>(att_dist);
            mat.att_color =
                float4{{static_cast<f32>(std::exp(-sig.x * att_dist)), static_cast<f32>(std::exp(-sig.y * att_dist)),
                        static_cast<f32>(std::exp(-sig.z * att_dist)), 1.0f}};
            mat.thickness = std::max(orig.thickness, static_cast<f32>(depth));
        }
    } else {
        mat.att_color = float4{{static_cast<f32>(tint.x), static_cast<f32>(tint.y), static_cast<f32>(tint.z), 1.0f}};
        mat.att_dist = static_cast<f32>(depth);
        mat.thickness = static_cast<f32>(depth);
    }

    u32 new_mat_index = static_cast<u32>(out_scene.materials.size());
    out_scene.materials.push_back(mat);
    out_scene.uv_transforms.push_back(out_scene.uv_transforms[mat_index]);
    for (u32 i = triangle_start; i < triangle_start + triangle_count; i++)
        out_scene.triangles[i].mat_index = new_mat_index;

    return new_mat_index;
}

static void parse_mesh(aiMesh *ai_mesh, const aiScene *ai_scene,
                       const std::vector<GltfSpecularOverride> &specular_overrides, SceneData &out_scene,
                       MaterialCache &material_cache, mat4 global_transform) {
    std::optional<vec3> emissive;
    u32 mat_index = parse_material(ai_scene, ai_mesh, specular_overrides, out_scene, material_cache, emissive);

    u32 triangle_start = static_cast<u32>(out_scene.triangles.size());
    append_mesh_triangles(ai_mesh, mat_index, global_transform, out_scene);
    u32 triangle_count = static_cast<u32>(out_scene.triangles.size()) - triangle_start;

    if (triangle_count > 0)
        mat_index = apply_glass_volume_from_tint(mat_index, triangle_start, triangle_count, out_scene);

    if (emissive.has_value() && triangle_count > 0)
        register_emissive_mesh(mat_index, *emissive, triangle_start, triangle_count, out_scene);
}

static void parse_camera(const aiCamera *ai_camera, SceneData &out_scene, mat4 global_transform) {
    vec3 position =
        vec3(global_transform * vec4(ai_camera->mPosition.x, ai_camera->mPosition.y, ai_camera->mPosition.z, 1.0f));
    vec3 look_dir =
        vec3(global_transform * vec4(ai_camera->mLookAt.x, ai_camera->mLookAt.y, ai_camera->mLookAt.z, 0.0f));
    vec3 look_at_world = position + look_dir;

    vec3 up = glm::normalize(vec3(global_transform * vec4(ai_camera->mUp.x, ai_camera->mUp.y, ai_camera->mUp.z, 0.0f)));

    ASSERT(ai_camera->mHorizontalFOV > 0 && ai_camera->mHorizontalFOV < PI,
           "hfov must be between 0 and 180 degrees exclusive");
    f32 fov_h_deg = ai_camera->mHorizontalFOV * (180.0f / static_cast<f32>(PI));
    f32 aspect = ai_camera->mAspect > 0.0f ? ai_camera->mAspect : DEFAULT_CAMERA_ASPECT;

    out_scene.cameras.emplace_back(position, look_at_world, up, fov_h_deg, aspect);
}

static void parse_light(const aiLight *ai_light, SceneData &out_scene, mat4 global_transform) {
    vec3 position =
        vec3(global_transform * vec4(ai_light->mPosition.x, ai_light->mPosition.y, ai_light->mPosition.z, 1.0f));
    mat3 global_rotation(global_transform);

    // glTF stores luminous intensity (cd = lm/sr) for point/spot lights
    // and illuminance (lx = lm/m^2) for directional lights
    vec3 lum_value = vec3(ai_light->mColorDiffuse.r, ai_light->mColorDiffuse.g, ai_light->mColorDiffuse.b);
    vec3 radiant_value = lum_value / LUMINOUS_EFFICACY;

    if (ai_light->mType == aiLightSource_POINT) {
        // point lights store the total power emitted over the full sphere (watts)
        vec3 power = radiant_value * (4.0f * PI);
        out_scene.lights.push_back(make_point_light(position, power));
    } else if (ai_light->mType == aiLightSource_SPOT) {
        f32 inner = ai_light->mAngleInnerCone;
        f32 outer = ai_light->mAngleOuterCone;
        vec3 dir = glm::normalize(global_rotation *
                                  vec3(ai_light->mDirection.x, ai_light->mDirection.y, ai_light->mDirection.z));
        // spotlights store the peak radiant intensity (W/sr)
        out_scene.lights.push_back(make_spot_light(position, radiant_value, dir, inner, outer));
    } else if (ai_light->mType == aiLightSource_DIRECTIONAL) {
        vec3 dir = glm::normalize(global_rotation *
                                  vec3(ai_light->mDirection.x, ai_light->mDirection.y, ai_light->mDirection.z));
        // directional lights store irradiance (W/m^2)
        out_scene.lights.push_back(make_directional_light(dir, radiant_value));
    } else {
        LOG_WARN("scene contains an unsupported light type: {}", static_cast<i32>(ai_light->mType));
    }
}

static void parse_node(aiNode *ai_node, const aiScene *ai_scene,
                       const std::vector<GltfSpecularOverride> &specular_overrides, SceneData &out_scene,
                       MaterialCache &material_cache, mat4 parent_transform) {
    mat4 local_transform = mat4_assimp_to_glm(ai_node->mTransformation);
    mat4 global_transform = parent_transform * local_transform;

    for (u32 i = 0; i < ai_scene->mNumCameras; i++) {
        aiCamera *ai_cam = ai_scene->mCameras[i];
        if (ai_cam->mName == ai_node->mName)
            parse_camera(ai_cam, out_scene, global_transform);
    }

    for (u32 i = 0; i < ai_scene->mNumLights; i++) {
        aiLight *ai_light = ai_scene->mLights[i];
        if (ai_light->mName == ai_node->mName)
            parse_light(ai_light, out_scene, global_transform);
    }

    for (u32 i = 0; i < ai_node->mNumMeshes; i++) {
        aiMesh *ai_mesh = ai_scene->mMeshes[ai_node->mMeshes[i]];
        parse_mesh(ai_mesh, ai_scene, specular_overrides, out_scene, material_cache, global_transform);
    }

    for (u32 i = 0; i < ai_node->mNumChildren; i++)
        parse_node(ai_node->mChildren[i], ai_scene, specular_overrides, out_scene, material_cache, global_transform);
}

SceneData read_gltf_scene(const char *file_name) {
    SceneData scene{};
    Assimp::Importer importer;
    const aiScene *ai_scene = importer.ReadFile(file_name, aiProcess_Triangulate | aiProcess_JoinIdenticalVertices |
                                                               aiProcess_CalcTangentSpace);

    if (!ai_scene || (ai_scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) || !ai_scene->mRootNode) {
        LOG_ERROR("while parsing scene {}: {}", file_name, importer.GetErrorString());
        return scene;
    }

    std::filesystem::path p(file_name);
    std::string texture_dir = p.parent_path().string();
    scene.texture_dir = texture_dir;
    parse_textures(ai_scene, scene, texture_dir.c_str());

    MaterialCache material_cache;
    std::vector<GltfSpecularOverride> specular_overrides = read_gltf_specular_overrides(file_name);
    mat4 identity(1.0f);
    parse_node(ai_scene->mRootNode, ai_scene, specular_overrides, scene, material_cache, identity);
    scene.build_lum_pref_sum();

    if (ai_scene->HasCameras() && !scene.cameras.empty()) {
        scene.chosen_camera = 0;
    }
    LOG_INFO("loaded scene: {} triangles, {} materials, {} lights, {} textures, {} cameras", scene.triangles.size(),
             scene.materials.size(), scene.lights.size(), scene.textures.size(), scene.cameras.size());

    return scene;
}
