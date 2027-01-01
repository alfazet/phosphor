#include "host/output.hpp"
#include "common/constants.h"

#include <algorithm>
#include <execution>
#include <ranges>

static std::vector<f32> resolve_hdr(u32 width, u32 height, const std::vector<float4> &flux,
                                    const std::vector<float4> &total_radiance, u64 total_photons, u32 sppm_rounds) {
    u32 n_pixels = width * height;
    std::vector<f32> hdr(static_cast<usize>(n_pixels) * 3);
    f32 inv_photons = (total_photons > 0) ? (1.0f / static_cast<f32>(total_photons)) : 0.0f;
    f32 inv_rounds = (sppm_rounds > 0) ? (1.0f / static_cast<f32>(sppm_rounds)) : 0.0f;

    auto indices = std::views::iota(0u, n_pixels);
    std::for_each(std::execution::par_unseq, indices.begin(), indices.end(), [&](u32 p) {
        float4 flux_and_r_sq = flux[p];
        f32 area = PI * flux_and_r_sq.w;

        f32 indirect_r = 0.0f, indirect_g = 0.0f, indirect_b = 0.0f;
        if (area > 0.0f) {
            f32 per_area = inv_photons / area;
            indirect_r = flux_and_r_sq.x * per_area;
            indirect_g = flux_and_r_sq.y * per_area;
            indirect_b = flux_and_r_sq.z * per_area;
        }

        const float4 &rad = total_radiance[p];
        usize base = static_cast<usize>(p) * 3;
        hdr[base + 0] = rad.x * inv_rounds + indirect_r;
        hdr[base + 1] = rad.y * inv_rounds + indirect_g;
        hdr[base + 2] = rad.z * inv_rounds + indirect_b;
    });

    return hdr;
}

static void write_job(const WriteJob &job) {
    std::vector<f32> hdr =
        resolve_hdr(job.width, job.height, job.flux, job.total_radiance, job.total_photons, job.sppm_rounds);
    ImageData image{job.path, job.width, job.height, job.exposure, job.tonemap, job.metadata, hdr};
    get_image_writer(job.format).write(image);
}

ImageWriter::ImageWriter() : worker([this] { this->worker_loop(); }) {}

ImageWriter::~ImageWriter() {
    flush();
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    cv_jobs.notify_one();
    if (worker.joinable())
        worker.join();
}

void ImageWriter::submit(const std::filesystem::path &path, u32 width, u32 height, f32 exposure, bool tonemap,
                         ImageFormat format, std::vector<float4> flux, std::vector<float4> total_radiance,
                         u64 total_photons, u32 sppm_rounds, const std::string &metadata) {
    WriteJob job{path,          width,       height,          exposure,
                 tonemap,       format,      std::move(flux), std::move(total_radiance),
                 total_photons, sppm_rounds, metadata};
    {
        std::lock_guard<std::mutex> lock(mutex);
        this->jobs.push(std::move(job));
        this->active_jobs++;
    }
    this->cv_jobs.notify_one();
}

void ImageWriter::flush() {
    std::unique_lock<std::mutex> lock(mutex);
    cv_flush.wait(lock, [this] { return this->jobs.empty() && this->active_jobs == 0; });
}

void ImageWriter::worker_loop() {
    while (true) {
        WriteJob job;
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv_jobs.wait(lock, [this] { return !this->jobs.empty() || this->stop; });
            if (this->jobs.empty() && this->stop)
                return;
            job = std::move(this->jobs.front());
            this->jobs.pop();
        }
        write_job(job);
        {
            std::lock_guard<std::mutex> lock(mutex);
            this->active_jobs--;
            if (this->active_jobs == 0 && this->jobs.empty()) {
                this->cv_flush.notify_all();
            }
        }
    }
}
