#pragma once

#include "ppr/training.hpp"

namespace ppr::training_files {

std::string digest(std::string_view contents);
std::string encode(const RouteLayout & layout, const std::vector<RoutePosition> & positions);
std::vector<RoutePosition> decode(const RouteLayout & layout, std::string_view contents);
std::string read(const std::filesystem::path & path, std::size_t maximum);
void publish(const std::filesystem::path & path,
             const std::function<void(const std::filesystem::path &)> & write);
void publish(const std::filesystem::path & path, std::string_view bytes);
bool identifier(std::string_view value);

} // namespace ppr::training_files
