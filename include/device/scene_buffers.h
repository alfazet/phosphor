#ifndef PHOSPHOR_SCENE_BUFFERS_H
#define PHOSPHOR_SCENE_BUFFERS_H

#ifdef __OPENCL_C_VERSION__

#include "common/bvh_node.h"
#include "common/light.h"
#include "common/material.h"
#include "common/texture_meta.h"
#include "common/triangle.h"
#include "common/typedefs.h"

typedef struct SceneGeometry {
    __global const BvhNode *bvh_nodes;
    __global const TriangleVertices *tri_verts;
    __global const TriangleNormals *tri_normals;
    __global const TriangleUvs *tri_uvs;
    __global const u32 *tri_mat_index;
} SceneGeometry;

typedef struct EmissiveGeometry {
    __global const TriangleVertices *verts;
    __global const TriangleNormals *normals;
    __global const TriangleUvs *uvs;
    __global const u32 *mat_index;
    __global const f32 *area_cdf;
} EmissiveGeometry;

typedef struct MaterialAssets {
    __global const Material *materials;
    __global const UvTransformBlock *uv_transforms;
    __global const TextureMeta *tex_meta;
    __global const u8 *tex_atlas;
} MaterialAssets;

typedef struct LightSet {
    __global const Light *lights;
    u32 n_lights;
    __global const f32 *lum_pref_sum;
    f32 total_lum;
} LightSet;

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_SCENE_BUFFERS_H

