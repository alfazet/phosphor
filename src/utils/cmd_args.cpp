#include "host/cmd_args.hpp"
#include "common/typedefs.h"
#include "host/logger.hpp"

#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <stdexcept>

bool parse_bool(const char *s, const char *arg_name) { return true; }

u32 parse_u32(const char *s, const char *arg_name) {
    u32 value;
    auto [ptr, ec] = std::from_chars(s, s + std::strlen(s), value);

    if (ec != std::errc() || *ptr != '\0') {
        throw InvalidValueError(std::string(arg_name));
    }

    return value;
}

f32 parse_f32(const char *s, const char *arg_name) {
    if (!s || *s == '\0' || std::isspace(static_cast<unsigned char>(*s))) {
        throw InvalidValueError(std::string(arg_name));
    }
    char *end = nullptr;
    f32 x = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(x)) {
        throw InvalidValueError(std::string(arg_name));
    }

    return x;
}

std::string parse_string(const char *s, const char *arg_name) {
    if (!s || *s == '\0') {
        throw MissingValueError(std::string(arg_name));
    }

    return s;
}

auto u32_range(u32 min, u32 max) {
    return [min, max](const char *s, const char *arg_name) {
        u32 value = parse_u32(s, arg_name);
        if (value < min || value > max) {
            throw InvalidValueError(std::string(arg_name) + " (expected " + std::to_string(min) +
                                    "..=" + std::to_string(max) + ")");
        }

        return value;
    };
}

auto f32_non_neg() {
    return [](const char *s, const char *arg_name) {
        f32 value = parse_f32(s, arg_name);
        if (value < 0.0f) {
            throw InvalidValueError(std::string(arg_name) + " (expected a non-negative float)");
        }

        return value;
    };
}

auto f32_range(f32 min, f32 max, bool inclusive_min = true) {
    return [min, max, inclusive_min](const char *s, const char *arg_name) {
        f32 value = parse_f32(s, arg_name);
        bool below = inclusive_min ? (value < min) : (value <= min);
        if (below || value > max) {
            throw InvalidValueError(std::string(arg_name) + " (expected " + (inclusive_min ? "[" : "(") +
                                    std::to_string(min) + ", " + std::to_string(max) + "])");
        }

        return value;
    };
}

using ParserFn = void (ArgParser::*)(ArgsList &);
std::unordered_map<std::string, ParserFn> ArgParser::flag_parsers = {
#define X(flag, field, type, parser, default_val, help) {flag, &ArgParser::parse_##field},
    ARG_TABLE(X)
#undef X
};

#define X(flag, field, type, parser, default_val, help)                                                                \
    void ArgParser::parse_##field(ArgsList &list) {                                                                    \
        if constexpr (std::is_same_v<type, bool>) {                                                                    \
            list.field = true;                                                                                         \
            list.provided_flags.insert(flag);                                                                          \
            this->arg_i--; /* no value follows */                                                                      \
            return;                                                                                                    \
        } else {                                                                                                       \
            if (this->arg_i >= this->n_args) {                                                                         \
                throw MissingValueError(flag);                                                                         \
            }                                                                                                          \
            list.field = parser(this->values[this->arg_i], #field);                                                    \
            list.provided_flags.insert(flag);                                                                          \
        }                                                                                                              \
    }
ARG_TABLE(X)
#undef X

void ArgParser::print_help() const {
    this->out << "usage: " << this->prog_name << " [flags]\nwhere:\n";
#define X(flag, field, type, parser, default_val, help)                                                                \
    this->out << "  " << std::left << std::setw(32) << flag << std::setw(80) << help << "(default: " << default_val    \
              << ")\n";
    ARG_TABLE(X)
#undef X
}

void ArgParser::print_values(const ArgsList &args) const {
#define X(flag, field, type, parser, default_val, help) LOG_INFO("{:<30} : {}", help, args.field);
    ARG_TABLE(X)
#undef X
}

std::string ArgParser::build_image_metadata(const ArgsList &args) const {
    std::ostringstream comment;
#define X(flag, field, type, parser, default_val, help) comment << std::format("{}={} ", flag, args.field);
    ARG_TABLE(X)
#undef X
    return comment.str();
}

ArgParser::ArgParser(usize n_args_, char **values_, std::ostream &out_)
    : n_args(n_args_), values(values_), prog_name(values_[0]), out(out_) {}

// assumes that CLI args are <flag_1> <value_1> <flag_2> <value_2> ...
ArgsList ArgParser::parse_all() {
    // skip prog_name
    this->arg_i++;
    ArgsList list{};

    while (this->arg_i < this->n_args) {
        const char *flag = this->values[this->arg_i];

        auto iter = flag_parsers.find(flag);
        if (iter == flag_parsers.end()) {
            throw UnknownFlagError(std::string(flag));
        }
        const auto &parser = iter->second;
        // move to the flag's value and parse it
        this->arg_i++;
        (this->*parser)(list);
        // move to the next flag
        this->arg_i++;
    }

    return list;
}
