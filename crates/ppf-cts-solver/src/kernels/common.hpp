// File: common.hpp
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

#ifndef COMMON_HPP
#define COMMON_HPP

#ifndef __device__
#define __device__
#define __host__
#endif

inline unsigned choose_block_size(unsigned n) {
    if (n <= 32) {
        return 32;
    } else if (n <= 64) {
        return 64;
    } else if (n <= 128) {
        return 128;
    } else {
        return 256;
    }
}

#endif
