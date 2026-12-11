#pragma once

// QFFL11b: shared Tier-2 host-RAM budget helper protecting Linux page-cache residency of the host PLE table.
// Both BG3 pageable checkpoints (QFFL11b) and QFFL12's s1 RAM state cache plug into this exact ceiling:
//   MemAvailable - ple_bytes - headroom_bytes >= 0.

#include <cstdint>

namespace fn::runtime {

constexpr int64_t host_headroom_bytes = int64_t(2) << 30;  // 2 GiB OS + PLE page-cache reserve

// Current Linux MemAvailable in bytes from /proc/meminfo (-1 if unreadable).
int64_t read_mem_available_bytes();

struct host_ram_budget {
    uint64_t ple_bytes           = 0;                    // host PLE table size when win.ple(), else 0 (back stage)
    int64_t  headroom_bytes      = host_headroom_bytes;  // reserved OS headroom
    int64_t  test_avail_override = -1;                   // >= 0: deterministic override for unit tests

    int64_t available_bytes() const {
        return test_avail_override >= 0 ? test_avail_override : read_mem_available_bytes();
    }

    // Remaining host RAM slack (bytes) after reserving ple_bytes, headroom_bytes, and want_bytes.
    // Returns < 0 when unreadable or when allocating want_bytes would intrude on PLE residency.
    int64_t slack_bytes(int64_t want_bytes = 0) const {
        const int64_t avail = available_bytes();
        if (avail < 0) {
            return -1;
        }
        return avail - static_cast<int64_t>(ple_bytes) - headroom_bytes - want_bytes;
    }

    bool can_allocate(int64_t want_bytes) const { return slack_bytes(want_bytes) >= 0; }
};

}  // namespace fn::runtime
