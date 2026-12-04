#include "host/parsers/utils.hpp"

#include <fstream>
#include <iostream>

void JsonCursor::skip_ws() {
    while (pos < src.size() && std::isspace(static_cast<u8>(src[pos])))
        pos++;
}

bool JsonCursor::consume(char ch) {
    skip_ws();
    if (pos < src.size() && src[pos] == ch) {
        pos++;
        return true;
    }

    return false;
}

bool JsonCursor::parse_string(std::string &out) {
    skip_ws();
    if (pos >= src.size() || src[pos] != '"')
        return false;
    pos++;
    out.clear();
    while (pos < src.size()) {
        char c = src[pos++];
        if (c == '"')
            return true;
        if (c == '\\' && pos < src.size()) {
            char esc = src[pos++];
            out.push_back(esc);
        } else {
            out.push_back(c);
        }
    }

    return false;
}

bool JsonCursor::parse_number(f32 &out) {
    skip_ws();
    if (pos >= src.size())
        return false;
    const char *start = src.data() + pos;
    char *end = nullptr;
    f32 val = std::strtof(start, &end);
    if (end == start)
        return false;
    pos += static_cast<usize>(end - start);
    out = val;

    return true;
}

bool JsonCursor::skip_value() {
    skip_ws();
    if (pos >= src.size())
        return false;
    char c = src[pos];
    if (c == '"') {
        std::string dummy;
        return parse_string(dummy);
    }
    if (c == '{' || c == '[') {
        char close = (c == '{') ? '}' : ']';
        pos++;
        if (consume(close))
            return true;
        while (pos < src.size()) {
            if (c == '{') {
                std::string key;
                if (!parse_string(key) || !consume(':'))
                    return false;
            }
            if (!skip_value())
                return false;
            if (consume(','))
                continue;
            return consume(close);
        }
        return false;
    }
    usize start = pos;
    while (pos < src.size() && src[pos] != ',' && src[pos] != '}' && src[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(src[pos]))) {
        pos++;
    }

    return pos > start;
}

std::string read_gltf_json_chunk(const char *file_name) {
    std::ifstream file(file_name, std::ios::binary);
    if (!file)
        return {};

    u32 header[3]{};
    file.read(reinterpret_cast<char *>(header), sizeof(header));
    if (file.gcount() == sizeof(header) && header[0] == 0x46546C67u) {
        u32 chunk_hdr[2]{};
        file.read(reinterpret_cast<char *>(chunk_hdr), sizeof(chunk_hdr));
        if (file.gcount() == sizeof(chunk_hdr) && chunk_hdr[1] == 0x4E4F534Au) {
            std::string json(chunk_hdr[0], '\0');
            file.read(json.data(), static_cast<std::streamsize>(chunk_hdr[0]));
            return (file.gcount() == static_cast<std::streamsize>(chunk_hdr[0])) ? json : std::string{};
        }
        return {};
    }

    file.clear();
    file.seekg(0, std::ios::end);
    std::streamoff size = file.tellg();
    if (size <= 0)
        return {};
    file.seekg(0, std::ios::beg);
    std::string json(static_cast<usize>(size), '\0');
    file.read(json.data(), size);

    return json;
}

bool parse_specular_ext(JsonCursor &cur, GltfSpecularOverride &out) {
    if (!cur.consume('{'))
        return cur.skip_value();
    out.present = true;
    if (cur.consume('}'))
        return true;

    std::string key;
    while (cur.parse_string(key) && cur.consume(':')) {
        if (key == "specularFactor") {
            f32 factor = 1.0f;
            if (!cur.parse_number(factor))
                return false;
            out.specular = factor;
        } else if (key == "specularColorFactor") {
            if (!cur.consume('['))
                return false;
            for (int i = 0; i < 3; i++) {
                if (!cur.parse_number(out.specular_color[i]))
                    return false;
                if (i < 2 && !cur.consume(','))
                    return false;
            }
            if (!cur.consume(']'))
                return false;
        } else if (!cur.skip_value()) {
            return false;
        }
        if (!cur.consume(','))
            return cur.consume('}');
    }

    return false;
}

bool parse_material_obj(JsonCursor &cur, GltfSpecularOverride &out) {
    if (!cur.consume('{'))
        return cur.skip_value();
    if (cur.consume('}'))
        return true;

    std::string key;
    while (cur.parse_string(key) && cur.consume(':')) {
        if (key == "extensions") {
            if (!cur.consume('{'))
                return false;
            if (!cur.consume('}')) {
                std::string ext_key;
                while (cur.parse_string(ext_key) && cur.consume(':')) {
                    if (ext_key == "KHR_materials_specular") {
                        if (!parse_specular_ext(cur, out))
                            return false;
                    } else if (!cur.skip_value()) {
                        return false;
                    }
                    if (!cur.consume(',')) {
                        if (!cur.consume('}'))
                            return false;
                        break;
                    }
                }
            }
        } else if (!cur.skip_value()) {
            return false;
        }
        if (!cur.consume(','))
            return cur.consume('}');
    }

    return false;
}

std::vector<GltfSpecularOverride> read_gltf_specular_overrides(const char *file_name) {
    std::string json = read_gltf_json_chunk(file_name);
    if (json.empty())
        return {};

    JsonCursor cur{json, 0};
    if (!cur.consume('{') || cur.consume('}'))
        return {};

    std::vector<GltfSpecularOverride> overrides;
    std::string key;
    while (cur.parse_string(key) && cur.consume(':')) {
        if (key == "materials") {
            if (!cur.consume('['))
                return {};
            if (!cur.consume(']')) {
                while (true) {
                    GltfSpecularOverride ov{};
                    if (!parse_material_obj(cur, ov))
                        return {};
                    overrides.push_back(ov);
                    if (!cur.consume(',')) {
                        if (!cur.consume(']'))
                            return {};
                        break;
                    }
                }
            }
            return overrides;
        }
        if (!cur.skip_value())
            return {};
        if (!cur.consume(','))
            break;
    }

    return overrides;
}
