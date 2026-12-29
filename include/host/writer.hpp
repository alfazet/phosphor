#ifndef PHOSPHOR_WRITERS_WRITER_HPP
#define PHOSPHOR_WRITERS_WRITER_HPP

#include "common/typedefs.h"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

enum class ImageFormat {
    Png,
    Exr,
};

struct ImageData {
    const std::filesystem::path &path;
    u32 width;
    u32 height;
    f32 exposure;
    bool tonemap;
    const std::string &metadata;
    const std::vector<f32> &hdr;
};

class ImageFormatWriter {
  public:
    virtual ~ImageFormatWriter() = default;

    virtual ImageFormat format() const = 0;

    virtual std::string_view name() const = 0;

    virtual std::string_view extension() const = 0;

    virtual bool supports_exposure() const = 0;

    virtual bool supports_tonemap() const = 0;

    virtual void write(const ImageData &image) const = 0;
};

const ImageFormatWriter &get_image_writer(ImageFormat format);

std::unique_ptr<ImageFormatWriter> make_png_writer();

std::unique_ptr<ImageFormatWriter> make_exr_writer();

f32 linear_to_srgb(f32 x);

f32 encode_ldr_channel(f32 x, f32 exposure, bool tonemap);

std::vector<u8> encode_hdr_to_ldr(const std::vector<f32> &hdr, f32 exposure, bool tonemap);

#endif // PHOSPHOR_WRITERS_WRITER_HPP
