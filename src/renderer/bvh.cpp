#include "host/bvh.hpp"
#include "common/bounding_box.h"
#include "common/bvh_node.h"
#include "common/constants.h"
#include "common/triangle.h"
#include "common/utils.h"
#include "host/glm_bundle.hpp"
#include "host/logger.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <vector>

struct TmpNode {
    BoundingBox bbox;
    i32 triangle_index;
    u32 left_child;
    u32 right_child;
};

struct SahBin {
    BoundingBox bbox = empty_bbox();
    u32 count = 0;
};

struct PrecomputedTriangles {
    std::vector<BoundingBox> bboxes;
    std::vector<vec3> centroids;
};

PrecomputedTriangles precompute_triangles(const std::vector<Triangle> &triangles) {
    PrecomputedTriangles out;
    out.bboxes.resize(triangles.size());
    out.centroids.resize(triangles.size());

    for (usize i = 0; i < triangles.size(); i++) {
        BoundingBox box = get_bounding_box(triangles[i]);
        out.bboxes[i] = box;
        out.centroids[i] = 0.5f * vec3(box.min.x + box.max.x, box.min.y + box.max.y, box.min.z + box.max.z);
    }
    return out;
}

u32 choose_sah_split(const PrecomputedTriangles &pre, const std::vector<u32> &indices, u32 start, u32 end,
                     const BoundingBox &centroid_bbox, u32 &out_axis, f32 &out_split_pos) {
    f32 best_cost = std::numeric_limits<f32>::infinity();
    u32 best_axis = 0;
    u32 best_bin = 0;

    for (u32 axis = 0; axis < 3; axis++) {
        f32 c_min = centroid_bbox.min.s[axis];
        f32 c_max = centroid_bbox.max.s[axis];
        f32 extent = c_max - c_min;
        if (extent < EPS)
            continue;

        std::array<SahBin, SAH_BINS> bins{};
        f32 scale = static_cast<f32>(SAH_BINS) / extent;
        for (u32 i = start; i < end; i++) {
            u32 tri_idx = indices[i];
            u32 bin_idx = static_cast<u32>((pre.centroids[tri_idx][axis] - c_min) * scale);
            bin_idx = std::min(bin_idx, SAH_BINS - 1);
            bins[bin_idx].count++;
            bins[bin_idx].bbox = merge(bins[bin_idx].bbox, pre.bboxes[tri_idx]);
        }

        std::array<f32, SAH_BINS - 1> left_area{};
        std::array<u32, SAH_BINS - 1> left_count{};
        BoundingBox left_box = empty_bbox();
        u32 running_left = 0;
        for (u32 b = 0; b < SAH_BINS - 1; b++) {
            running_left += bins[b].count;
            left_count[b] = running_left;
            if (bins[b].count > 0)
                left_box = merge(left_box, bins[b].bbox);
            left_area[b] = (running_left > 0) ? bbox_surface_area(left_box) : 0.0f;
        }

        BoundingBox right_box = empty_bbox();
        u32 running_right = 0;
        for (u32 b = SAH_BINS - 1; b > 0; b--) {
            u32 rb = b;
            running_right += bins[rb].count;
            if (bins[rb].count > 0)
                right_box = merge(right_box, bins[rb].bbox);
            if (left_count[rb - 1] == 0 || running_right == 0)
                continue;

            f32 cost =
                left_area[rb - 1] * static_cast<f32>(left_count[rb - 1]) + bbox_surface_area(right_box) * running_right;
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_bin = rb;
            }
        }
    }

    if (!std::isfinite(best_cost))
        return 0;

    out_axis = best_axis;
    f32 c_min = centroid_bbox.min.s[best_axis];
    f32 c_max = centroid_bbox.max.s[best_axis];
    out_split_pos = c_min + (c_max - c_min) * (static_cast<f32>(best_bin) / static_cast<f32>(SAH_BINS));

    return 1;
}

u32 partition_primitives(const PrecomputedTriangles &pre, std::vector<u32> &indices, u32 start, u32 end,
                         const BoundingBox &node_bbox, const BoundingBox &centroid_bbox, u32 depth) {
    u32 count = end - start;
    if (count > 2 && depth + 3 < BVH_STACK_SIZE) {
        u32 axis = 0;
        f32 split_pos = 0.0f;
        if (choose_sah_split(pre, indices, start, end, centroid_bbox, axis, split_pos)) {
            auto it = std::partition(indices.begin() + start, indices.begin() + end,
                                     [&](u32 tri_idx) { return pre.centroids[tri_idx][axis] < split_pos; });
            u32 mid = static_cast<u32>(it - indices.begin());
            if (mid > start && mid < end)
                return mid;
        }
    }

    u32 fallback_axis = get_longest_axis(node_bbox);
    u32 mid = start + count / 2;
    std::nth_element(indices.begin() + start, indices.begin() + mid, indices.begin() + end,
                     [&](u32 a, u32 b) { return pre.centroids[a][fallback_axis] < pre.centroids[b][fallback_axis]; });

    return mid;
}

u32 build_tmp(const PrecomputedTriangles &pre, std::vector<u32> &indices, u32 start, u32 end, std::vector<TmpNode> &tmp,
              u32 depth, u32 &max_depth) {
    max_depth = std::max(max_depth, depth);
    u32 idx = static_cast<u32>(tmp.size());
    tmp.push_back({});

    // leaf node
    if (end == start + 1) {
        TmpNode &node = tmp[idx];
        node.triangle_index = static_cast<i32>(indices[start]);
        node.bbox = pre.bboxes[indices[start]];
        node.left_child = 0;
        node.right_child = 0;
        return idx;
    }

    BoundingBox node_bbox = empty_bbox();
    BoundingBox centroid_bbox = empty_bbox();
    for (u32 i = start; i < end; i++) {
        u32 tri_idx = indices[i];
        node_bbox = merge(node_bbox, pre.bboxes[tri_idx]);
        expand_aabb(centroid_bbox, vec3_to_float4(pre.centroids[tri_idx]));
    }

    tmp[idx].bbox = node_bbox;
    tmp[idx].triangle_index = -1;

    u32 mid = partition_primitives(pre, indices, start, end, node_bbox, centroid_bbox, depth);
    u32 left_idx = build_tmp(pre, indices, start, mid, tmp, depth + 1, max_depth);
    u32 right_idx = build_tmp(pre, indices, mid, end, tmp, depth + 1, max_depth);
    tmp[idx].left_child = left_idx;
    tmp[idx].right_child = right_idx;

    return idx;
}

// left child is always placed right after the parent
// right child is placed somewhere after the parent and is pointed to by a skip pointer
void flatten(const std::vector<TmpNode> &tmp, u32 tmp_idx, std::vector<BvhNode> &bvh) {
    u32 idx = static_cast<u32>(bvh.size());
    bvh.push_back({});
    bvh[idx].bbox = tmp[tmp_idx].bbox;
    u32 tri_idx = (tmp[tmp_idx].triangle_index < 0) ? BVH_INTERNAL_NODE : static_cast<u32>(tmp[tmp_idx].triangle_index);
    bvh[idx].bbox.min.w = as_float(tri_idx);

    // non-leaf node
    if (tmp[tmp_idx].triangle_index == -1) {
        flatten(tmp, tmp[tmp_idx].left_child, bvh);
        bvh[idx].bbox.max.w = as_float(bvh.size());
        flatten(tmp, tmp[tmp_idx].right_child, bvh);
    }
}

Bvh::Bvh(const std::vector<Triangle> &triangles) {
    ASSERT(!triangles.empty(), "cannot build BVH from an empty triangle list");
    PrecomputedTriangles pre = precompute_triangles(triangles);

    std::vector<u32> indices(triangles.size());
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<TmpNode> tmp;
    tmp.reserve(2 * triangles.size());
    u32 max_depth = 0;
    build_tmp(pre, indices, 0, static_cast<u32>(triangles.size()), tmp, 0, max_depth);
    ASSERT(max_depth + 1 < BVH_STACK_SIZE, "BVH depth {} requires stack size >= {}, more than allowed max of {}",
           max_depth, max_depth + 2, BVH_STACK_SIZE);

    this->nodes.reserve(2 * triangles.size() - 1);
    flatten(tmp, 0, this->nodes);
}

const BoundingBox &Bvh::get_bbox() const { return this->nodes[0].bbox; }
