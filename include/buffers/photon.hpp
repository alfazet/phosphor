#ifndef PHOSPHOR_PHOTON_BUFFERS_HPP
#define PHOSPHOR_PHOTON_BUFFERS_HPP

#include "common/typedefs.h"
#include "host/opencl_ctx.hpp"

struct PhotonBuffers {
    cl::Buffer d_sorted_photon_pos;
    cl::Buffer d_sorted_photon_power; // RGBE encoded
    cl::Buffer d_sorted_photon_dir;   // octahedral encoded
    cl::Buffer d_photon_hashes;

    cl::Buffer d_cell_counts;
    cl::Buffer d_cell_start;
    cl::Buffer d_cell_end;

    u32 n_photons = 0;

    void alloc(ClContext &ctx, u32 max_photons, u32 bucket_count);
};

#endif // PHOSPHOR_PHOTON_BUFFERS_HPP
