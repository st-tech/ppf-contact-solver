// File: env_options.hpp
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Every environment variable the Metal backend reads, in one place. No other file under metal/ calls getenv
// (.github/workflows/scripts/check-env-reads.py enforces it). A variable that
// no script, workflow, test, tool or doc sets does not belong here: delete the
// read and the branch behind it.
//
// | variable | meaning |
// |---|---|
// | `PPF_METAL_POISON_ALLOC` | what a fresh allocation holds: unset or empty leaves it, `0` zeroes it, anything else fills the debug pattern (`make fixtures-poisoned`) |
//
// Each accessor returns getenv's pointer unchanged; what an empty or missing
// value means stays with the caller that decides it.

#pragma once

#include <cstdlib>

namespace metal_env {

inline const char *poison_alloc() { return std::getenv("PPF_METAL_POISON_ALLOC"); }

}  // namespace metal_env
