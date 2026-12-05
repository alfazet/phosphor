#include "buffers/geometry.hpp"
#include "buffers/utils.hpp"
#include "host/logger.hpp"

struct SoaTriangleBuffers {
    cl::Buffer verts;
    cl::Buffer normals;
    cl::Buffer uvs;
    cl::Buffer mat_index;
};

static SoaTriangleBuffers upload_triangle_soa(ClContext &ctx, const std::vector<Triangle> &tris) {
    u32 count = static_cast<u32>(tris.size());
    std::vector<TriangleVertices> verts(count);
    std::vector<TriangleNormals> normals(count);
    std::vector<TriangleUvs> uvs(count);
    std::vector<u32> mat_indices(count);

    for (u32 i = 0; i < count; i++) {
        const auto &t = tris[i];
        verts[i] = {t.v0, t.v1, t.v2};
        normals[i] = {t.n0, t.n1, t.n2};
        uvs[i] = {t.uv0, t.uv1, t.uv2, {}};
        mat_indices[i] = t.mat_index;
    }

    return {
        copy_vector_to_device(ctx, verts),
        copy_vector_to_device(ctx, normals),
        copy_vector_to_device(ctx, uvs),
        copy_vector_to_device(ctx, mat_indices),
    };
}

void GeometryBuffers::upload(ClContext &ctx, const SceneData &scene, const Bvh &bvh) {
    n_triangles = static_cast<u32>(scene.triangles.size());
    n_e_triangles = static_cast<u32>(scene.emissive_triangles.size());

    SoaTriangleBuffers main_soa = upload_triangle_soa(ctx, scene.triangles);
    d_tri_verts = std::move(main_soa.verts);
    d_tri_normals = std::move(main_soa.normals);
    d_tri_uvs = std::move(main_soa.uvs);
    d_tri_mat_index = std::move(main_soa.mat_index);

    std::vector<TriangleTangents> tangents(n_triangles);
    for (u32 i = 0; i < n_triangles; i++) {
        const auto &t = scene.triangles[i];
        tangents[i] = {t.t0, t.t1, t.t2};
    }
    d_tri_tangents = copy_vector_to_device(ctx, tangents);

    SoaTriangleBuffers emis_soa = upload_triangle_soa(ctx, scene.emissive_triangles);
    d_etri_verts = std::move(emis_soa.verts);
    d_etri_normals = std::move(emis_soa.normals);
    d_etri_uvs = std::move(emis_soa.uvs);
    d_etri_mat_index = std::move(emis_soa.mat_index);
    d_etri_area_cdf = copy_vector_to_device(ctx, scene.emissive_area_cdf);

    d_bvh_nodes = copy_vector_to_device(ctx, bvh.nodes);

    LOG_INFO("geometry data uploaded: {} triangles, {} emissive triangles, {} BVH nodes", n_triangles, n_e_triangles,
             bvh.nodes.size());
}
