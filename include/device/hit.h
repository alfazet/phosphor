#ifndef PHOSPHOR_HIT_H
#define PHOSPHOR_HIT_H

#ifdef __OPENCL_C_VERSION__

#include "common/bounding_box.h"
#include "common/bvh_node.h"
#include "common/constants.h"
#include "common/triangle.h"
#include "common/typedefs.h"
#include "common/utils.h"

typedef struct HitRecord {
    f32 t;
    f32 u;
    f32 v;
    u32 tri_index;
    u32 mat_index;
} HitRecord;

typedef struct SurfaceHit {
    float4 position;
    float4 normal;
    float4 shading_normal;
    float2 uv;
    f32 t;
    u32 mat_index;
    u32 tri_index;
    bool front_face;
} SurfaceHit;

inline float4 compute_bary(f32 bary_x, f32 bary_y, float4 v0, float4 v1, float4 v2) {
    f32 w0 = 1.0f - bary_x - bary_y;
    f32 w1 = bary_x;
    f32 w2 = bary_y;

    float4 result;
    result.x = w0 * v0.x + w1 * v1.x + w2 * v2.x;
    result.y = w0 * v0.y + w1 * v1.y + w2 * v2.y;
    result.z = w0 * v0.z + w1 * v1.z + w2 * v2.z;
    result.w = 0.0f;

    return result;
}

inline bool intersect_triangle(u32 tri_idx, float4 origin, float4 dir, __global const TriangleVertices *tri_verts,
                               __global const u32 *tri_mat_index, f32 t_min, f32 t_max, HitRecord *hit_rec) {
    TriangleVertices tri_v = tri_verts[tri_idx];
    float4 e1 = tri_v.v1 - tri_v.v0;
    float4 e2 = tri_v.v2 - tri_v.v0;

    float4 h = cross(dir, e2);
    f32 a = dot(e1, h);
    if (fabs(a) < EPS)
        return false;

    f32 f = 1.0f / a;
    float4 s = origin - tri_v.v0;
    f32 u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f)
        return false;

    float4 q = cross(s, e1);
    f32 v = f * dot(dir, q);
    if (v < 0.0f || u + v > 1.0f)
        return false;

    f32 t = f * dot(e2, q);
    if (t < t_min || t > t_max)
        return false;

    hit_rec->t = t;
    hit_rec->u = u;
    hit_rec->v = v;
    hit_rec->tri_index = tri_idx;
    hit_rec->mat_index = tri_mat_index[tri_idx];

    return true;
}

inline bool intersect_aabb(BoundingBox bbox, float4 origin, float4 dir, f32 t_min, f32 t_max) {
    float4 inv_d = 1.0f / dir;
    float4 t0 = (bbox.min - origin) * inv_d;
    float4 t1 = (bbox.max - origin) * inv_d;
    float4 t_near = fmin(t0, t1);
    float4 t_far = fmax(t0, t1);

    t_min = fmax(t_min, fmax(t_near.x, fmax(t_near.y, t_near.z)));
    t_max = fmin(t_max, fmin(t_far.x, fmin(t_far.y, t_far.z)));
    return t_max > t_min;
}

inline bool scene_intersect(__global const BvhNode *tree, __global const TriangleVertices *tri_verts,
                            __global const u32 *tri_mat_index, float4 origin, float4 dir, f32 t_min, f32 t_max,
                            HitRecord *hit_rec) {
    i32 stack_top = 0;
    u32 stack[BVH_STACK_SIZE];

    stack[0] = 0;
    bool found = false;
    f32 closest = t_max;

    while (stack_top >= 0) {
        u32 index = stack[stack_top];
        BvhNode node = tree[index];
        stack_top--;

        if (!intersect_aabb(node.bbox, origin, dir, t_min, closest))
            continue;

        u32 triangle_index = as_uint(node.bbox.min.w);
        if (triangle_index != BVH_INTERNAL_NODE) {
            HitRecord candidate;
            if (intersect_triangle(triangle_index, origin, dir, tri_verts, tri_mat_index, t_min, closest, &candidate)) {
                closest = candidate.t;
                *hit_rec = candidate;
                found = true;
            }
            continue;
        }
        if (stack_top + 2 >= BVH_STACK_SIZE)
            continue;

        u32 right_child = as_uint(node.bbox.max.w);
        stack_top++;
        stack[stack_top] = right_child;
        stack_top++;
        stack[stack_top] = index + 1;
    }

    return found;
}

inline bool scene_occluded(__global const BvhNode *tree, __global const TriangleVertices *tri_verts,
                           __global const u32 *tri_mat_index, float4 origin, float4 dir, f32 t_min, f32 t_max) {
    i32 stack_top = 0;
    u32 stack[BVH_STACK_SIZE];

    stack[0] = 0;
    while (stack_top >= 0) {
        u32 index = stack[stack_top];
        BvhNode node = tree[index];
        stack_top--;

        if (!intersect_aabb(node.bbox, origin, dir, t_min, t_max))
            continue;

        u32 triangle_index = as_uint(node.bbox.min.w);
        if (triangle_index != BVH_INTERNAL_NODE) {
            HitRecord candidate;
            if (intersect_triangle(triangle_index, origin, dir, tri_verts, tri_mat_index, t_min, t_max, &candidate))
                return true;
            continue;
        }
        if (stack_top + 2 >= BVH_STACK_SIZE)
            continue;

        u32 right_child = as_uint(node.bbox.max.w);
        stack_top++;
        stack[stack_top] = right_child;
        stack_top++;
        stack[stack_top] = index + 1;
    }

    return false;
}

inline SurfaceHit build_surface_hit(const HitRecord *hit_rec, float4 origin, float4 dir,
                                    __global const TriangleVertices *tri_verts,
                                    __global const TriangleNormals *tri_normals, __global const TriangleUvs *tri_uvs) {
    SurfaceHit surf_hit;
    surf_hit.t = hit_rec->t;
    surf_hit.mat_index = hit_rec->mat_index;
    surf_hit.tri_index = hit_rec->tri_index;
    surf_hit.position = origin + dir * hit_rec->t;

    f32 u = hit_rec->u, v = hit_rec->v;
    f32 w = 1.0f - u - v;

    TriangleNormals tn = tri_normals[hit_rec->tri_index];
    float4 interp_normal = normalize(compute_bary(u, v, tn.n0, tn.n1, tn.n2));

    TriangleVertices tv = tri_verts[hit_rec->tri_index];
    float4 face_cross = cross(tv.v1 - tv.v0, tv.v2 - tv.v0);
    f32 face_len = length(face_cross);
    float4 outward_geom = (face_len > EPS) ? (face_cross / face_len) : interp_normal;

    bool front_face = dot(dir, outward_geom) < 0.0f;
    surf_hit.front_face = front_face;
    surf_hit.normal = front_face ? outward_geom : -outward_geom;
    surf_hit.shading_normal = front_face ? interp_normal : -interp_normal;

    TriangleUvs tuv = tri_uvs[hit_rec->tri_index];
    surf_hit.uv =
        (float2)(w * tuv.uv0.x + u * tuv.uv1.x + v * tuv.uv2.x, w * tuv.uv0.y + u * tuv.uv1.y + v * tuv.uv2.y);

    return surf_hit;
}

inline void compute_hit_tbn(float4 normal, TriangleTangents tt, f32 u, f32 v, float4 *tangent, float4 *bitangent) {
    f32 w = 1.0f - u - v;
    float4 t_raw = w * tt.t0 + u * tt.t1 + v * tt.t2;
    f32 handedness = (t_raw.w < 0.0f) ? -1.0f : 1.0f;
    float4 t_dir = (float4)(t_raw.x, t_raw.y, t_raw.z, 0.0f);
    t_dir = t_dir - normal * dot(normal, t_dir);
    if (dot(t_dir, t_dir) > EPS * EPS) {
        *tangent = normalize(t_dir);
        *bitangent = handedness * cross(normal, *tangent);
    } else {
        make_tbn(normal, tangent, bitangent);
    }
}

#endif // __OPENCL_C_VERSION__

#endif // PHOSPHOR_HIT_H
