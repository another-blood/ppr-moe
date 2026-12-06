#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppr {

using ExpertId = std::int32_t;
using ExpertSet = std::vector<ExpertId>;

struct RouteLayout {
    std::string model;
    std::vector<std::size_t> experts;
    std::vector<std::size_t> top_k;
    void validate() const;
    bool operator==(const RouteLayout & other) const;
};

enum class RoutePhase : std::uint8_t { prefill, decode };

struct RoutePosition {
    std::uint64_t position;
    RoutePhase phase;
    std::vector<std::optional<ExpertSet>> sites;
};

// One authoritative stream. The host advances this object only after a
// committed forward, using missing entries to describe observation gaps.
class RouteHistory {
public:
    explicit RouteHistory(RouteLayout layout, std::size_t retained);

    bool commit(RoutePosition route);
    void fork(std::uint64_t next_position);
    const RouteLayout & layout() const { return layout_; }
    const std::vector<RoutePosition> & tail() const { return tail_; }
    std::uint64_t revision() const { return revision_; }
    std::uint64_t next_position() const { return next_position_; }
    bool started() const { return started_; }

private:
    RouteLayout layout_;
    std::size_t retained_;
    std::vector<RoutePosition> tail_;
    std::uint64_t revision_ = 0;
    std::uint64_t next_position_ = 0;
    bool started_ = false;
};

void canonicalize(ExpertSet & ids, std::size_t experts, std::size_t top_k);

} // namespace ppr
