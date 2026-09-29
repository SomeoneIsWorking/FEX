// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>

namespace FEXCore::Utils {
// FEX assumes an operating page size of 4096
// To work around build systems that build on a 16k/64k page size, define our page size here
// Don't use the system provided PAGE_SIZE define because of this.
constexpr size_t FEX_PAGE_SIZE = 4096;
// Size and alignment for guard regions. Hosts with pages larger than 4K (16K on Apple Silicon)
// emulate 4K guest pages, and a guard smaller than a host page ends up mapped accessible, so
// use the Windows allocation granularity, a multiple of any supported host page size.
constexpr size_t FEX_GUARD_SIZE = 0x10000;
constexpr size_t FEX_PAGE_SHIFT = 12;
constexpr size_t FEX_PAGE_MASK = ~(FEX_PAGE_SIZE - 1);
} // namespace FEXCore::Utils
