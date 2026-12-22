// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>

namespace FEXCore::IR {
class IRListView;
struct IROp_Header;
} // namespace FEXCore::IR

namespace FEXCore::CPU {
enum FallbackABI {
  FABI_F80_I16_F32_PTR,
  FABI_F80_I16_F64_PTR,
  FABI_F80_I16_I16_PTR,
  FABI_F80_I16_I32_PTR,
  FABI_F32_I16_F80_PTR,
  FABI_F64_I16_F80_PTR,
  FABI_F64_F64_PTR,
  FABI_F64_F64_F64_PTR,
  FABI_I16_I16_F80_PTR,
  FABI_I32_I16_F80_PTR,
  FABI_I64_I16_F80_PTR,
  FABI_I64_I16_F80_F80_PTR,
  FABI_F80_I16_F80_PTR,
  FABI_F80_I16_F80_F80_PTR,
  FABI_F80x2_I16_F80_PTR,
  FABI_F64x2_F64_PTR,
  FABI_I32_I64_I64_V128_V128_I16,
  FABI_I32_V128_V128_I16,
  // The dispatcher's own routines, in front of the call of the same shape
  FABI_F80_ADD,
  FABI_F80_SUB,
  FABI_F80_MUL,
  FABI_F80_TO_F32,
  FABI_F80_TO_F64,
  FABI_F80_DIV,
  FABI_F80_SQRT,
  FABI_F80_COMPARE,
  FABI_F80_TO_I16,
  FABI_F80_TO_I32,
  FABI_F80_TO_I64,
  FABI_F80_TRUNCATE_TO_I16,
  FABI_F80_TRUNCATE_TO_I32,
  FABI_F80_TRUNCATE_TO_I64,
  FABI_UNKNOWN,
};
struct FallbackInfo {
  FallbackABI ABI;
  FEXCore::Core::FallbackHandlerIndex HandlerIndex;
};

class InterpreterOps {
public:
  static void FillFallbackIndexPointers(Core::FallbackABIInfo* Info, uint64_t* ABIHandlers);
  static bool GetFallbackHandler(const IR::IROp_Header* IROp, FallbackInfo* Info);
};
} // namespace FEXCore::CPU
