#include "buffers/image.hpp"
#include "buffers/utils.hpp"

void ImageBuffers::alloc(ClContext &ctx) {
    this->d_hit_point_pos = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_hit_point_normal = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_hit_point_throughput = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_hit_point_albedo_occ = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_hit_point_direct = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_hit_point_emission = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_hit_point_valid = alloc_zeroed_buffer<u8>(ctx, this->n_pixels);
    this->d_accumulated_flux = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    this->d_sppm_photon_count = alloc_zeroed_buffer<f32>(ctx, this->n_pixels);
    this->d_radiance = alloc_zeroed_buffer<float4>(ctx, this->n_pixels);
    ctx.queue.finish();
}
