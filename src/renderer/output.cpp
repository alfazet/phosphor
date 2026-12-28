#include "host/output.hpp"
#include "common/constants.h"
#include "host/logger.hpp"

#include "stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <execution>
#include <fstream>
#include <ranges>
#include <string_view>

// IEC 61966-2-1 sRGB transfer curve
static inline f32 linear_to_srgb(f32 x) {
    x = std::clamp(x, 0.0f, 1.0f);
    if (x <= 0.0031308f)
        return x * 12.92f;

    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

// https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve
static inline f32 encode_ldr_channel(f32 x, f32 exposure, bool tonemap) {
    x *= exposure;
    f32 out = x;
    if (tonemap) {
        f32 a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
        out = (x * (a * x + b)) / (x * (c * x + d) + e);
    }

    return linear_to_srgb(out);
}

static std::vector<u8> resolve_hdr_to_ldr(u32 width, u32 height, f32 exposure, bool tonemap,
                                          const std::vector<float4> &flux, const std::vector<float4> &total_radiance,
                                          u64 total_photons, u32 sppm_rounds) {
    u32 n_pixels = width * height;
    std::vector<u8> ldr(n_pixels * 3);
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
        f32 r = rad.x * inv_rounds + indirect_r;
        f32 g = rad.y * inv_rounds + indirect_g;
        f32 b = rad.z * inv_rounds + indirect_b;
        ldr[p * 3 + 0] = static_cast<u8>(encode_ldr_channel(r, exposure, tonemap) * 255.0f);
        ldr[p * 3 + 1] = static_cast<u8>(encode_ldr_channel(g, exposure, tonemap) * 255.0f);
        ldr[p * 3 + 2] = static_cast<u8>(encode_ldr_channel(b, exposure, tonemap) * 255.0f);
    });

    return ldr;
}

static u32 png_crc32(const u8 *data, usize len) {
    u32 crc = 0xFFFFFFFFu;
    for (usize i = 0; i < len; i++) {
        crc ^= data[i];
        for (u32 b = 0; b < 8; b++)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
    }

    return crc ^ 0xFFFFFFFFu;
}

static void write_be32(std::ostream &out, u32 value) {
    const u8 bytes[4] = {
        static_cast<u8>((value >> 24) & 0xFFu),
        static_cast<u8>((value >> 16) & 0xFFu),
        static_cast<u8>((value >> 8) & 0xFFu),
        static_cast<u8>((value >> 0) & 0xFFu),
    };
    out.write(reinterpret_cast<const char *>(bytes), 4);
}

static void write_png_text_chunk(std::ostream &out, std::string_view keyword, std::string_view text) {
    std::vector<u8> chunk;
    chunk.reserve(4 + keyword.size() + 1 + text.size());
    chunk.insert(chunk.end(), {'t', 'E', 'X', 't'});
    chunk.insert(chunk.end(), keyword.begin(), keyword.end());
    chunk.push_back('\0');
    for (char ch : text)
        chunk.push_back(ch == '\0' ? ' ' : static_cast<u8>(ch));

    u32 payload_len = static_cast<u32>(chunk.size() - 4);
    u32 crc = png_crc32(chunk.data(), chunk.size());
    write_be32(out, payload_len);
    out.write(reinterpret_cast<const char *>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
    write_be32(out, crc);
}

void write_job(const WriteJob &job) {
    std::vector<u8> ldr = resolve_hdr_to_ldr(job.width, job.height, job.exposure, job.tonemap, job.flux,
                                             job.total_radiance, job.total_photons, job.sppm_rounds);

    struct PngWriteCtx {
        const WriteJob *job;
        bool ok = false;
    } ctx{&job};

    auto write_callback = [](void *raw_ctx, void *data, int size) {
        auto *ctx = static_cast<PngWriteCtx *>(raw_ctx);
        const auto *png = static_cast<const u8 *>(data);
        constexpr usize iend_size = 12;
        if (size < static_cast<int>(iend_size)) {
            LOG_ERROR("invalid PNG buffer generated for {}", ctx->job->path.c_str());
            return;
        }

        std::ofstream file(ctx->job->path, std::ios::binary | std::ios::trunc);
        if (!file) {
            LOG_ERROR("failed to open {} for writing", ctx->job->path.c_str());
            return;
        }

        const usize body_size = static_cast<usize>(size) - iend_size;
        file.write(reinterpret_cast<const char *>(png), static_cast<std::streamsize>(body_size));
        if (!ctx->job->metadata.empty())
            write_png_text_chunk(file, "Comment", ctx->job->metadata);
        file.write(reinterpret_cast<const char *>(png + body_size), static_cast<std::streamsize>(iend_size));

        ctx->ok = static_cast<bool>(file);
        if (!ctx->ok)
            LOG_ERROR("failed to write PNG data for {}", ctx->job->path.c_str());
    };

    if (!stbi_write_png_to_func(write_callback, &ctx, static_cast<i32>(job.width), static_cast<i32>(job.height), 3,
                                ldr.data(), static_cast<i32>(job.width) * 3) ||
        !ctx.ok) {
        LOG_ERROR("failed to encode PNG for {}", job.path.c_str());
    }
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
                         std::vector<float4> flux, std::vector<float4> total_radiance, u64 total_photons,
                         u32 sppm_rounds, const std::string &metadata) {
    WriteJob job{path,          width,       height,  exposure, tonemap, std::move(flux), std::move(total_radiance),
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
