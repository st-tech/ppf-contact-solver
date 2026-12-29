// File: arena_handle.hpp
// Code: GitHub Copilot
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// THE NAME `ArenaHandle`, AND NOT A SECOND DECLARATION OF WHAT IT NAMES.
//
// A device allocation crosses every boundary in this project as (arena id, byte
// offset) rather than as a pointer, and `seam/backend_abi.h` is where that
// type is declared: one declaration, compiled by nvcc, by the Metal shader
// compiler's host half, by a host C++ compiler and mirrored once in Rust. This
// file used to carry a second definition of the same four fields, which is the
// mirror pair the seam exists to remove, and it stopped being merely untidy the
// moment one translation unit read both: the two are distinct types to a C++
// compiler however identical their layout, so a call passing one where the
// other is expected does not compile, and a translation unit including both
// headers does not compile at all.
//
// So the alias is the whole file. Every existing consumer keeps its spelling,
// and `ArenaHandle` and `BeHandle` are now one type rather than two that agree.

#ifndef ARENA_HANDLE_HPP
#define ARENA_HANDLE_HPP

#include "seam/backend_abi.h"

typedef BeHandle ArenaHandle;

// Kept, and not redundant with the ABI header's own pins. Those state what the
// seam requires; these state what the code spelling `ArenaHandle` requires, and
// the alignment one in particular is what a generated entry point's offset
// arithmetic depends on.
static_assert(sizeof(ArenaHandle) == 16, "arena handle ABI changed");
static_assert(alignof(ArenaHandle) == alignof(unsigned),
              "arena handle alignment changed");

#endif
