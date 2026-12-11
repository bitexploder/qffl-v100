#include "fn/runtime/host_budget.h"

#include <cstdio>
#include <string_view>

namespace fn::runtime {

int64_t read_mem_available_bytes() {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return -1;
    }
    char    key[64] = {};
    int64_t kb      = -1;
    char    line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::sscanf(line, "%63[^:]: %lld", key, reinterpret_cast<long long *>(&kb)) == 2 &&
            std::string_view(key) == "MemAvailable") {
            std::fclose(f);
            return kb * 1024;
        }
    }
    std::fclose(f);
    return -1;
}

}  // namespace fn::runtime
