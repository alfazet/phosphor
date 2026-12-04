#ifndef PHOSPHOR_IMAGE_BUFFERS_HPP
#define PHOSPHOR_IMAGE_BUFFERS_HPP

#include "common/camera.h"
#include "common/typedefs.h"
#include "host/opencl_ctx.hpp"

struct ImageBuffers {
    cl::Buffer d_hit_point_pos;
    cl::Buffer d_hit_point_normal;
    cl::Buffer d_hit_point_throughput;
    cl::Buffer d_hit_point_albedo_occ;
    cl::Buffer d_hit_point_direct;
    cl::Buffer d_hit_point_emission;
    cl::Buffer d_hit_point_valid;
    cl::Buffer d_accumulated_flux; // .rgb = accumulated indirect flux, .w = squared search radius
    cl::Buffer d_sppm_photon_count;
    cl::Buffer d_radiance;

    CameraParams camera{};
    u32 image_width = 0;
    u32 image_height = 0;
    u32 n_pixels = 0;

    void alloc(ClContext &ctx);
};

#endif // PHOSPHOR_IMAGE_BUFFERS_HPP
