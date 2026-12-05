#include "buffers/rendering.hpp"

void RenderingBuffers::upload_scene(ClContext &ctx, const SceneData &scene, const Bvh &bvh) {
    this->geometry_buf.upload(ctx, scene, bvh);
    this->shading_buf.upload(ctx, scene, bvh.get_bbox());
}

void RenderingBuffers::alloc_photon_buffers(ClContext &ctx, u32 max_photons, u32 bucket_count) {
    this->photon_buf.alloc(ctx, max_photons, bucket_count);
}

void RenderingBuffers::alloc_image_buffers(ClContext &ctx, const CameraParams &cam, u32 width, u32 height) {
    this->image_buf.camera = cam;
    this->image_buf.image_width = width;
    this->image_buf.image_height = height;
    this->image_buf.n_pixels = width * height;
    this->image_buf.alloc(ctx);
}

void RenderingBuffers::set_trace_rays_args(cl::Kernel &kernel, u32 seed, u32 direct_samples, u32 max_bounces,
                                           f32 ray_offset) const {
    const auto &g = this->geometry_buf;
    const auto &s = this->shading_buf;
    const auto &i = this->image_buf;
    set_kernel_args(kernel, i.camera, i.image_width, i.image_height, seed, direct_samples, max_bounces, ray_offset,
                    g.d_tri_verts, g.d_tri_normals, g.d_tri_tangents, g.d_tri_uvs, g.d_bvh_nodes, g.d_tri_mat_index,
                    g.n_triangles, s.d_materials, s.d_uv_transforms, s.d_tex_meta, s.d_tex_atlas, s.d_lights,
                    s.n_lights, s.d_lum_pref_sum, s.total_lum, s.scene_center, s.scene_radius, g.d_etri_verts,
                    g.d_etri_normals, g.d_etri_uvs, g.d_etri_mat_index, g.d_etri_area_cdf, s.d_envmap_data,
                    s.envmap_width, s.envmap_height, s.has_envmap, i.d_hit_point_pos, i.d_hit_point_normal,
                    i.d_hit_point_throughput, i.d_hit_point_albedo_occ, i.d_hit_point_direct, i.d_hit_point_emission,
                    i.d_hit_point_valid);
}

void RenderingBuffers::set_emit_photons_args(cl::Kernel &kernel, u32 batch_offset, u32 photons_to_emit,
                                             u32 max_photon_bounces, u32 seed, f32 ray_offset, u32 max_photons,
                                             cl::Buffer &out_photon_pos, cl::Buffer &out_photon_power,
                                             cl::Buffer &out_photon_dir, cl::Buffer &out_n_photons) const {
    const auto &g = this->geometry_buf;
    const auto &s = this->shading_buf;
    set_kernel_args(kernel, s.d_lights, s.n_lights, max_photons, batch_offset, photons_to_emit, max_photon_bounces,
                    seed, ray_offset, g.d_bvh_nodes, g.d_tri_verts, g.d_tri_normals, g.d_tri_tangents, g.d_tri_uvs,
                    g.d_tri_mat_index, g.n_triangles, g.d_etri_verts, g.d_etri_normals, g.d_etri_uvs,
                    g.d_etri_mat_index, g.d_etri_area_cdf, s.d_materials, s.d_uv_transforms, s.d_tex_meta,
                    s.d_tex_atlas, s.d_lum_pref_sum, s.total_lum, s.scene_center, s.scene_radius, out_photon_pos,
                    out_photon_power, out_photon_dir, out_n_photons);
}

void RenderingBuffers::set_hash_photons_args(cl::Kernel &kernel, const cl::Buffer &photon_pos, u32 n_photons,
                                             SpatialHashGrid grid) const {
    const auto &p = this->photon_buf;
    set_kernel_args(kernel, photon_pos, n_photons, grid, p.d_photon_hashes, p.d_cell_counts);
}

void RenderingBuffers::set_scatter_args(cl::Kernel &kernel, cl::Buffer &unsorted_photon_pos,
                                        cl::Buffer &unsorted_photon_power, cl::Buffer &unsorted_photon_dir,
                                        u32 n_photons) const {
    const auto &p = this->photon_buf;
    set_kernel_args(kernel, unsorted_photon_pos, unsorted_photon_power, unsorted_photon_dir, p.d_photon_hashes,
                    p.d_cell_end, n_photons, p.d_sorted_photon_pos, p.d_sorted_photon_power, p.d_sorted_photon_dir);
}

void RenderingBuffers::set_gather_flux_args(cl::Kernel &kernel, SpatialHashGrid grid, f32 sppm_alpha) const {
    const auto &p = this->photon_buf;
    const auto &i = this->image_buf;
    set_kernel_args(kernel, i.d_hit_point_pos, i.d_hit_point_normal, i.d_hit_point_throughput, i.d_hit_point_albedo_occ,
                    i.d_hit_point_direct, i.d_hit_point_emission, i.d_hit_point_valid, i.n_pixels,
                    p.d_sorted_photon_pos, p.d_sorted_photon_power, p.d_sorted_photon_dir, p.n_photons, p.d_cell_start,
                    p.d_cell_end, grid, sppm_alpha, i.d_accumulated_flux, i.d_sppm_photon_count, i.d_radiance);
}
