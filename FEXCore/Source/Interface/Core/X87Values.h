// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Core/CoreState.h>

#include <cstdint>

// x87 values as host floats
//
// Inside a block an x87 value can live in an FPR as a float or a double that equals it. A tagged one is zero, a
// normal number, an infinity, or a tag: a NaN whose low bits name the slot of CpuStateFrame::X87Slots that has the
// 80-bit value without its sign. The tag's own sign bit is the value's, so changing a sign needs no check. Tagged
// values are never denormal, which the host may read as zero. An untagged one is a float or double as the guest's
// memory had it: denormal, or a NaN that is a NaN.
//
// The JIT computes on them directly and checks the result's exponent. A tag or any other special operand gives a
// result that fails the check, and then the handler repeats the operation on the 80-bit values.

namespace FEXCore::CPU::X87 {
// A result passes when its exponent plus one has one of these bits: from 2^-768 for a double and 2^-95 for a float,
// far enough above the denormals that a flushed operand cannot have changed it.
constexpr uint32_t EXPONENT_MASK = 0x700;

// Set in a float's tag when its slot has a double, as after an operation of 53 bits in a block made for 24
constexpr uint32_t TAG_DOUBLE_BIT = 4;

// What a handler is told in TMP2; operands are in VTMP1 and VTMP2
struct Descriptor {
  static constexpr uint32_t SLOT_BITS = 4;
  static constexpr uint32_t RESULT_64 = 4;
  static constexpr uint32_t A = 5;
  static constexpr uint32_t B = 7;
  // Offsets from A and B
  static constexpr uint32_t IS_64 = 0;
  static constexpr uint32_t TAGGED = 1;
  static constexpr uint32_t OPERAND_BITS = 2;
};
static_assert(Core::CpuStateFrame::NUM_X87_SLOTS == 1U << Descriptor::SLOT_BITS);

constexpr uint32_t MakeDescriptor(uint8_t Slot, bool Result64, bool A64, bool ATagged, bool B64, bool BTagged) {
  return Slot | (uint32_t(Result64) << Descriptor::RESULT_64) | (uint32_t(A64) << (Descriptor::A + Descriptor::IS_64)) |
         (uint32_t(ATagged) << (Descriptor::A + Descriptor::TAGGED)) | (uint32_t(B64) << (Descriptor::B + Descriptor::IS_64)) |
         (uint32_t(BTagged) << (Descriptor::B + Descriptor::TAGGED));
}
} // namespace FEXCore::CPU::X87
