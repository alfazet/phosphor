#ifndef PHOSPHOR_OUTPUT_HPP
#define PHOSPHOR_OUTPUT_HPP

#include "common/typedefs.h"
#include "host/writer.hpp"

#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

struct WriteJob {
    std::filesystem::path path;
    u32 width;
    u32 height;
    f32 exposure;
    bool tonemap;
    ImageFormat format;
    std::vector<float4> flux;
    std::vector<float4> total_radiance;
    u64 total_photons;
    u32 sppm_rounds;
    std::string metadata;
};

class ImageWriter {
  public:
    ImageWriter();

    ~ImageWriter();

    void submit(const std::filesystem::path &path, u32 width, u32 height, f32 exposure, bool tonemap,
                ImageFormat format, std::vector<float4> flux, std::vector<float4> total_radiance, u64 total_photons,
                u32 sppm_rounds, const std::string &metadata);

    void flush();

  private:
    void worker_loop();

    std::thread worker;
    std::mutex mutex;
    std::condition_variable cv_jobs;
    std::condition_variable cv_flush;
    std::queue<WriteJob> jobs;
    u32 active_jobs = 0;
    bool stop = false;
};

#endif // PHOSPHOR_OUTPUT_HPP
