#pragma once

#include <charconv>
#include <stdexcept>
#include <string>

inline int number(const std::string &arg, int min, int max) {
    const char *end = arg.data() + arg.size();
    int scale = 1;
    if (arg[1] == 'd') {
        if (arg.back() == 'k' || arg.back() == 'K')
            scale = 1024;
        if (arg.back() == 'm' || arg.back() == 'M')
            scale = 1024 * 1024;
        if (scale != 1)
            --end;
    }
    int n;
    auto result = std::from_chars(arg.data() + 2, end, n);
    if (result.ec != std::errc() || result.ptr != end || n < 1 || n > max / scale ||
        n * scale < min)
        throw std::invalid_argument("Invalid option: " + arg);
    return n * scale;
}
