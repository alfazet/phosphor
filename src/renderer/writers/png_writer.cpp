#include "host/logger.hpp"
#include "host/writer.hpp"

#include "stb_image_write.h"

#include <fstream>
#include <string_view>
#include <vector>

namespace {

u32 png_crc32(const u8 *data, usize len) {
    u32 crc = 0xFFFFFFFFu;
    for (usize i = 0; i < len; i++) {
        crc ^= data[i];
        for (u32 b = 0; b < 8; b++)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
    }

    return crc ^ 0xFFFFFFFFu;
}

void write_be32(std::ostream &out, u32 value) {
    const u8 bytes[4] = {
        static_cast<u8>((value >> 24) & 0xFFu),
        static_cast<u8>((value >> 16) & 0xFFu),
        static_cast<u8>((value >> 8) & 0xFFu),
        static_cast<u8>((value >> 0) & 0xFFu),
    };
    out.write(reinterpret_cast<const char *>(bytes), 4);
}

void write_png_text_chunk(std::ostream &out, std::string_view keyword, std::string_view text) {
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

class PngWriter : public ImageFormatWriter {
  public:
    ImageFormat format() const override { return ImageFormat::Png; }

    std::string_view name() const override { return "PNG"; }

    std::string_view extension() const override { return "png"; }

    bool supports_exposure() const override { return true; }

    bool supports_tonemap() const override { return true; }

    void write(const ImageData &image) const override {
        std::vector<u8> ldr = encode_hdr_to_ldr(image.hdr, image.exposure, image.tonemap);

        struct PngWriteCtx {
            const ImageData *image;
            bool ok = false;
        } ctx{&image};

        auto write_callback = [](void *raw_ctx, void *data, int size) {
            auto *ctx = static_cast<PngWriteCtx *>(raw_ctx);
            const auto *png = static_cast<const u8 *>(data);
            constexpr usize iend_size = 12;
            if (size < static_cast<int>(iend_size)) {
                LOG_ERROR("invalid PNG buffer generated for {}", ctx->image->path.c_str());
                return;
            }

            std::ofstream file(ctx->image->path, std::ios::binary | std::ios::trunc);
            if (!file) {
                LOG_ERROR("failed to open {} for writing", ctx->image->path.c_str());
                return;
            }

            const usize body_size = static_cast<usize>(size) - iend_size;
            file.write(reinterpret_cast<const char *>(png), static_cast<std::streamsize>(body_size));
            if (!ctx->image->metadata.empty())
                write_png_text_chunk(file, "Comment", ctx->image->metadata);
            file.write(reinterpret_cast<const char *>(png + body_size), static_cast<std::streamsize>(iend_size));

            ctx->ok = static_cast<bool>(file);
            if (!ctx->ok)
                LOG_ERROR("failed to write PNG data for {}", ctx->image->path.c_str());
        };

        if (!stbi_write_png_to_func(write_callback, &ctx, static_cast<i32>(image.width), static_cast<i32>(image.height),
                                    3, ldr.data(), static_cast<i32>(image.width) * 3) ||
            !ctx.ok) {
            LOG_ERROR("failed to encode PNG for {}", image.path.c_str());
        }
    }
};

} // namespace

std::unique_ptr<ImageFormatWriter> make_png_writer() { return std::make_unique<PngWriter>(); }
