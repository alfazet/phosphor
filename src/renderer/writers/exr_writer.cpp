#include "host/logger.hpp"
#include "host/writer.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>
#include <vector>

namespace {

void write_le32(std::ostream &out, u32 value) {
    const u8 bytes[4] = {
        static_cast<u8>((value >> 0) & 0xFFu),
        static_cast<u8>((value >> 8) & 0xFFu),
        static_cast<u8>((value >> 16) & 0xFFu),
        static_cast<u8>((value >> 24) & 0xFFu),
    };
    out.write(reinterpret_cast<const char *>(bytes), 4);
}

void write_le_i32(std::ostream &out, i32 value) {
    u32 bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    write_le32(out, bits);
}

void write_le64(std::ostream &out, u64 value) {
    const u8 bytes[8] = {
        static_cast<u8>((value >> 0) & 0xFFu),  static_cast<u8>((value >> 8) & 0xFFu),
        static_cast<u8>((value >> 16) & 0xFFu), static_cast<u8>((value >> 24) & 0xFFu),
        static_cast<u8>((value >> 32) & 0xFFu), static_cast<u8>((value >> 40) & 0xFFu),
        static_cast<u8>((value >> 48) & 0xFFu), static_cast<u8>((value >> 56) & 0xFFu),
    };
    out.write(reinterpret_cast<const char *>(bytes), 8);
}

void write_le_f32(std::ostream &out, f32 value) {
    u32 bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    write_le32(out, bits);
}

void write_cstr(std::ostream &out, std::string_view s) {
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    const char nul = '\0';
    out.write(&nul, 1);
}

void write_exr_attr_header(std::ostream &out, std::string_view name, std::string_view type, i32 size) {
    write_cstr(out, name);
    write_cstr(out, type);
    write_le_i32(out, size);
}

void write_exr_box2i(std::ostream &out, i32 x_min, i32 y_min, i32 x_max, i32 y_max) {
    write_le_i32(out, x_min);
    write_le_i32(out, y_min);
    write_le_i32(out, x_max);
    write_le_i32(out, y_max);
}

class ExrWriter : public ImageFormatWriter {
  public:
    ImageFormat format() const override { return ImageFormat::Exr; }

    std::string_view name() const override { return "HDR EXR"; }

    std::string_view extension() const override { return "exr"; }

    bool supports_exposure() const override { return false; }

    bool supports_tonemap() const override { return false; }

    void write(const ImageData &image) const override {
        if (image.width == 0 || image.height == 0) {
            LOG_ERROR("invalid EXR dimensions {}x{} for {}", image.width, image.height, image.path.c_str());
            return;
        }

        constexpr usize bytes_per_pixel = 3 * sizeof(f32);
        const usize row_bytes = static_cast<usize>(image.width) * bytes_per_pixel;
        if (row_bytes > static_cast<usize>(std::numeric_limits<i32>::max())) {
            LOG_ERROR("EXR scanline too large ({} bytes) for {}", row_bytes, image.path.c_str());
            return;
        }

        std::ofstream file(image.path, std::ios::binary | std::ios::trunc);
        if (!file) {
            LOG_ERROR("failed to open {} for writing", image.path.c_str());
            return;
        }

        // OpenEXR magic number and version
        write_le32(file, 20000630u);
        write_le32(file, 2u);

        constexpr i32 chlist_size = 3 * 18 + 1;
        write_exr_attr_header(file, "channels", "chlist", chlist_size);
        const char *channel_names[3] = {"B", "G", "R"};
        for (const char *ch_name : channel_names) {
            write_cstr(file, ch_name);
            write_le_i32(file, 2); // FLOAT
            const u8 flags_and_reserved[4] = {0, 0, 0, 0};
            file.write(reinterpret_cast<const char *>(flags_and_reserved), 4);
            write_le_i32(file, 1); // xSampling
            write_le_i32(file, 1); // ySampling
        }
        const char nul = '\0';
        file.write(&nul, 1);

        if (!image.metadata.empty()) {
            write_exr_attr_header(file, "comments", "string", static_cast<i32>(image.metadata.size()));
            for (char ch : image.metadata) {
                const char safe = (ch == '\0') ? ' ' : ch;
                file.write(&safe, 1);
            }
        }

        write_exr_attr_header(file, "compression", "compression", 1);
        const u8 no_compression = 0;
        file.write(reinterpret_cast<const char *>(&no_compression), 1);

        const i32 x_max = static_cast<i32>(image.width) - 1;
        const i32 y_max = static_cast<i32>(image.height) - 1;
        write_exr_attr_header(file, "dataWindow", "box2i", 16);
        write_exr_box2i(file, 0, 0, x_max, y_max);

        write_exr_attr_header(file, "displayWindow", "box2i", 16);
        write_exr_box2i(file, 0, 0, x_max, y_max);

        write_exr_attr_header(file, "lineOrder", "lineOrder", 1);
        const u8 increasing_y = 0;
        file.write(reinterpret_cast<const char *>(&increasing_y), 1);

        write_exr_attr_header(file, "pixelAspectRatio", "float", 4);
        write_le_f32(file, 1.0f);

        write_exr_attr_header(file, "screenWindowCenter", "v2f", 8);
        write_le_f32(file, 0.0f);
        write_le_f32(file, 0.0f);

        write_exr_attr_header(file, "screenWindowWidth", "float", 4);
        write_le_f32(file, 1.0f);

        file.write(&nul, 1);

        const u64 offset_table_pos = static_cast<u64>(file.tellp());
        const u64 data_start = offset_table_pos + static_cast<u64>(image.height) * sizeof(u64);
        const u64 block_stride = 8u + static_cast<u64>(row_bytes);
        for (u32 y = 0; y < image.height; y++)
            write_le64(file, data_start + static_cast<u64>(y) * block_stride);

        const usize w = image.width;
        std::vector<f32> row_buf(w * 3);
        for (u32 y = 0; y < image.height; y++) {
            const usize src_row = static_cast<usize>(y) * w * 3;
            for (usize x = 0; x < w; x++) {
                row_buf[x] = image.hdr[src_row + x * 3 + 2];
                row_buf[w + x] = image.hdr[src_row + x * 3 + 1];
                row_buf[2 * w + x] = image.hdr[src_row + x * 3 + 0];
            }
            write_le_i32(file, static_cast<i32>(y));
            write_le_i32(file, static_cast<i32>(row_bytes));
            for (f32 v : row_buf)
                write_le_f32(file, v);
        }

        if (!file)
            LOG_ERROR("failed to write EXR data to {}", image.path.c_str());
    }
};

} // namespace

std::unique_ptr<ImageFormatWriter> make_exr_writer() { return std::make_unique<ExrWriter>(); }
