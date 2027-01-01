#include "host/writer.hpp"
#include "host/logger.hpp"

#include <algorithm>
#include <cmath>
#include <execution>
#include <ranges>

// IEC 61966-2-1 sRGB transfer curve
f32 linear_to_srgb(f32 x) {
    x = std::clamp(x, 0.0f, 1.0f);
    if (x <= 0.0031308f)
        return x * 12.92f;

    return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

// https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve
f32 encode_ldr_channel(f32 x, f32 exposure, bool tonemap) {
    x *= exposure;
    f32 out = x;
    if (tonemap) {
        f32 a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
        out = (x * (a * x + b)) / (x * (c * x + d) + e);
    }

    return linear_to_srgb(out);
}

std::vector<u8> encode_hdr_to_ldr(const std::vector<f32> &hdr, f32 exposure, bool tonemap) {
    u32 n_pixels = static_cast<u32>(hdr.size() / 3);
    std::vector<u8> ldr(hdr.size());

    auto indices = std::views::iota(0u, n_pixels);
    std::for_each(std::execution::par_unseq, indices.begin(), indices.end(), [&](u32 p) {
        usize base = static_cast<usize>(p) * 3;
        ldr[base + 0] = static_cast<u8>(encode_ldr_channel(hdr[base + 0], exposure, tonemap) * 255.0f);
        ldr[base + 1] = static_cast<u8>(encode_ldr_channel(hdr[base + 1], exposure, tonemap) * 255.0f);
        ldr[base + 2] = static_cast<u8>(encode_ldr_channel(hdr[base + 2], exposure, tonemap) * 255.0f);
    });

    return ldr;
}

const ImageFormatWriter &get_image_writer(ImageFormat format) {
    static const std::unique_ptr<ImageFormatWriter> writers[] = {
        make_png_writer(),
        make_exr_writer(),
    };
    for (const auto &writer : writers) {
        if (writer->format() == format)
            return *writer;
    }

    UNREACHABLE("unavailable image format");
}
