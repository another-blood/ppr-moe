#pragma once

#include "ppr/expert_source.hpp"

#include <charconv>
#include <ostream>
#include <string_view>

namespace ppr {

template<class Integer>
Integer parse_integer(std::string_view text) {
    Integer value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument("invalid integer: " + std::string(text));
    }
    return value;
}

inline void json_string(std::ostream & out, std::string_view text) {
    out << '"';
    constexpr char hex[] = "0123456789abcdef";
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out << '\\' << c;
        } else if (c < 32) {
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else {
            out << c;
        }
    }
    out << '"';
}

inline void write_identity(std::ostream & out, const FileIdentity & identity) {
    out << "{\"device\":" << identity.device << ",\"inode\":" << identity.inode
        << ",\"size\":" << identity.size << ",\"mtime_s\":" << identity.mtime_s
        << ",\"mtime_ns\":" << identity.mtime_ns << ",\"ctime_s\":" << identity.ctime_s
        << ",\"ctime_ns\":" << identity.ctime_ns << ",\"check\":\"fstat\"}";
}

inline void write_error(std::ostream & out, const Error & error) {
    out << "{\"error\":";
    json_string(out, failure_name(error.failure));
    out << ",\"message\":";
    json_string(out, error.what());
    out << ",\"bytes_read\":" << error.bytes_read << ",\"offset\":" << error.offset
        << ",\"errno\":" << error.system_error << "}\n";
}

} // namespace ppr
