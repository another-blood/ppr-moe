#pragma once

#include "ppr/expert_buffer.hpp"

namespace ppr {

enum class CsPolicy { single, shared, fixed };

struct ResidencyConfig {
    CsPolicy policy = CsPolicy::single;
    std::size_t budget = 0;
    std::size_t layer_slots = 0;
    std::size_t quota_percent = 100;
};

struct ResidencyLayer {
    std::array<std::size_t, 3> role_bytes;
    std::size_t experts;
    std::size_t top_k;
};

struct ResidencyPlan {
    struct Layer {
        ResidencyLayer layout;
        std::size_t stride;
        std::size_t target;
        std::size_t first_slot;
        std::size_t offset;
    };

    CsPolicy policy = CsPolicy::single;
    std::vector<Layer> layers;
    std::size_t slots = 0;
    std::size_t bytes = 0;
    std::size_t shared_stride = 0;
};

std::vector<ResidencyLayer> residency_layout(const ExpertSource & source);
ResidencyPlan plan_residency(const std::vector<ResidencyLayer> & layers, ResidencyConfig config);
const char * cs_policy_name(CsPolicy policy);

struct ResidencyStats {
    std::uint64_t requests = 0;
    std::uint64_t hits = 0;
    std::uint64_t hit_bytes = 0;
    std::uint64_t evictions = 0;
    std::size_t slots = 0;
    std::size_t bytes = 0;
};

// The synchronous executor owns this cache. The HS worker never accesses it.
class ExpertResidency {
public:
    ExpertResidency(ResidencyPlan plan, const std::shared_ptr<AllocationLedger> & ledger,
                    bool pretouch = false);
    bool contains(std::size_t layer, std::size_t expert) const;
    bool copy(std::size_t layer, std::size_t expert, Role role, void * destination, std::size_t bytes);
    void retain(std::size_t layer, std::size_t expert, const std::array<const void *, 3> & blocks);
    ResidencyStats stats() const { return stats_; }
    bool pretouched() const { return pretouched_; }

private:
    static constexpr std::size_t missing = SIZE_MAX;
    struct Entry {
        std::size_t layer = missing;
        std::size_t expert = 0;
        std::uint64_t last_use = 0;
    };
    struct LayerState {
        std::vector<std::size_t> slots;
        std::size_t occupied = 0;
    };

    unsigned char * payload(std::size_t slot, std::size_t layer) const;
    std::size_t replacement(std::size_t layer) const;

    ResidencyPlan plan_;
    AllocationLedger::Allocation memory_;
    std::vector<Entry> entries_;
    std::vector<LayerState> layers_;
    ResidencyStats stats_;
    std::uint64_t clock_ = 0;
    bool pretouched_ = false;
};

} // namespace ppr
