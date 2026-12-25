// SPDX-License-Identifier: MIT
#include "FEXCore/Utils/LogManager.h"
#include "Interface/Core/Interpreter/Fallbacks/FallbackOpHandler.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"
#include "FEXCore/IR/IR.h"
#include "FEXCore/Utils/Profiler.h"
#include "FEXCore/Core/HostFeatures.h"
#include "Interface/Core/Addressing.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdint.h>

// This file adds a pass to process X87 stack instructions.
// These instructions are marked in IR.json with `X87: true` and are generated
// by X87 guest instructions.
// The way is works is that there's a virtual stack `StackData`, where we load and store
// and apply the operations in a block of code. Once the block finishes, we emit the necessary operations
// that we recorded onto the virtual stack. This allows us to save a lot of code movement
// to and from stack registers, top management and valid flags. It also allows us to
// perform memcpy optimizations like the one performed in STORESTACKMEM.
//
// By default we run on the fast path - i.e. we assume all values are in the stack and we have a complete
// stack overview. However, if we encounter a value that's not in the virtual stack - maybe it was added
// to the stack in a previous block, we move onto the slow path which loads and stores values to the stack
// registers.
// Once in a slow path, we won't return to the fast pass until the beginning of the following block.
//
// A value can be held as a host float (Interface/Core/X87Values.h) as well as in 80 bits, and is converted when it is
// first needed the other way: arithmetic wants host floats at a precision of 24 or 53 bits, the context 80 bits.

namespace FEXCore::IR {

// FIXME(pmatos): copy from OpcodeDispatcher.h
static uint32_t MMBaseOffset() {
  return static_cast<uint32_t>(offsetof(Core::CPUState, mm[0][0]));
}

// Similar helper to the one in OpcodeDispatcher.h except we do not
// need to handle flags, etc.
template<typename T>
static void DeriveOp(Ref& RefV, IROps NewOp, IREmitter::IRPair<T> Expr) {
  Expr.first->Header.Op = NewOp;
  RefV = Expr;
}

enum class StackSlot { UNUSED, INVALID, VALID };
// FixedSizeStack is a model of the x87 Stack where each element in this
// fixed size stack lives at an offset from top. The top of the stack is at
// index 0.
template<typename T>
class FixedSizeStack {
public:
  struct StackSlotEntry final {
    StackSlot Type = StackSlot::UNUSED;
    T Value = T::Invalid;
  };

  static constexpr uint8_t size = 8;

  // Real top as an offset from stored top value (or the one at the beginning of the block)
  // For example, if we start and push a value to our simulated stack, because we don't
  // update top straight away the TopOffset is 1.
  // If SlowPath is true, then TopOffset is always zero.
  int8_t TopOffset = 0;

  FixedSizeStack() = default;

  void push(const T& Value) {
    rotate();
    buffer.front() = {StackSlot::VALID, Value};
  }

  // Rotate the elements with the direction controlled by Right
  void rotate(bool Right = true) {
    if (Right) {
      std::rotate(buffer.begin(), buffer.end() - 1, buffer.end());
      TopOffset++;
    } else {
      std::rotate(buffer.begin(), buffer.begin() + 1, buffer.end());
      TopOffset--;
    }
  }

  void pop() {
    buffer.front() = {StackSlot::INVALID, T::Invalid};
    rotate(false);
  }

  const StackSlotEntry& top(size_t Offset = 0) const {
    return buffer[Offset];
  }

  T& at(size_t Offset) {
    return buffer[Offset].Value;
  }

  void setTop(const T& Value, size_t Offset = 0) {
    buffer[Offset] = {StackSlot::VALID, Value};
  }

  bool isValid(size_t Offset) const {
    return buffer[Offset].Type == StackSlot::VALID;
  }

  void clear() {
    buffer.fill({StackSlot::UNUSED, T::Invalid});
    TopOffset = 0;
  }

  void dump() const {
    LogMan::Msg::DFmt("-- Stack");

    for (size_t i = 0; i < buffer.size(); i++) {
      const auto& [Valid, Element] = buffer[i];
      if (Valid == StackSlot::VALID) {
        LogMan::Msg::DFmt("| ST{}: 0x{:x}", i, (uintptr_t)(Element.StackDataNode));
      } else if (Valid == StackSlot::INVALID) {
        LogMan::Msg::DFmt("| ST{}: INVALID", i);
      }
    }
    LogMan::Msg::DFmt("--");
  }

  void setTagInvalid(size_t Index) {
    buffer[Index].Type = StackSlot::INVALID;
  }

  // Returns a mask to set in AbridgedTagWord
  uint8_t getValidMask() const {
    uint8_t Mask = 0;
    for (size_t i = 0; i < buffer.size(); i++) {
      if (buffer[i].Type == StackSlot::VALID) {
        Mask |= 1U << i;
      }
    }
    return Mask;
  }

  // Returns a mask to set in AbridgedTagWord
  uint8_t getInvalidMask() const {
    uint8_t Mask = 0;
    for (size_t i = 0; i < buffer.size(); i++) {
      if (buffer[i].Type == StackSlot::INVALID) {
        Mask |= 1U << i;
      }
    }
    return Mask;
  }

private:
  std::array<StackSlotEntry, size> buffer {};
};

class X87StackOptimization final : public Pass {
public:
  X87StackOptimization(const FEXCore::HostFeatures& Features, OpSize GPROpSize)
    : Features(Features)
    , GPROpSize(GPROpSize) {
    FEX_CONFIG_OPT(ReducedPrecision, X87REDUCEDPRECISION);
    ReducedPrecisionMode = ReducedPrecision;
  }
  void Run(IREmitter* Emit) override;

private:
  const FEXCore::HostFeatures& Features;
  const OpSize GPROpSize;
  bool ReducedPrecisionMode;
  FEX_CONFIG_OPT(DisableVixlIndirectCalls, DISABLE_VIXL_INDIRECT_RUNTIME_CALLS);

  // Helpers
  Ref RotateRight8(uint32_t V, Ref Amount);

  void F80SplitStore_Helper(const IROp_StoreStackMem* Op, Ref StackNode, Ref AddrNode, Ref Offset, OpSize Align, MemOffsetType OffsetType,
                            uint8_t OffsetScale) {
    IREmit->_StoreMemFPR(OpSize::i64Bit, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
    auto Upper = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, StackNode, 1);

    // Store the Upper part of the register (the remaining 2 bytes) into memory.
    AddressMode A {.Base = AddrNode,
                   .Index = Op->Offset.IsInvalid() ? nullptr : Offset,
                   .Offset = 8,
                   .IndexType = MemOffsetType::SXTX,
                   .IndexScale = OffsetScale,
                   .AddrSize = OpSize::i64Bit};
    A = SelectAddressMode(IREmit, A, GPROpSize, Features.SupportsTSOImm9, false, false, OpSize::i16Bit);
    IREmit->_StoreMemGPR(OpSize::i16Bit, Upper, A.Base, A.Index, OpSize::i64Bit, MemOffsetType::SXTX, A.IndexScale);
  }

  void Store80BitToMem(const IROp_StoreStackMem* Op, Ref StackNode, Ref AddrNode, Ref Offset, OpSize Align, MemOffsetType OffsetType,
                       uint8_t OffsetScale) {
    if (Features.SupportsSVE()) {
      AddressMode A {.Base = AddrNode,
                     .Index = Op->Offset.IsInvalid() ? nullptr : Offset,
                     .IndexType = MemOffsetType::SXTX,
                     .IndexScale = OffsetScale,
                     .AddrSize = OpSize::i64Bit};
      AddrNode = LoadEffectiveAddress(IREmit, A, GPROpSize, false);
      IREmit->_StoreMemX87SVEOptPredicate(OpSize::i128Bit, OpSize::i16Bit, StackNode, AddrNode);
    } else {
      F80SplitStore_Helper(Op, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
    }
  }

  void StoreStackMem_Helper(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode) {
    LOGMAN_THROW_A_FMT(!ReducedPrecisionMode, "Full precision mode expected.");

    Ref AddrNode = IR.GetNode(Op->Addr);
    Ref Offset = IR.GetNode(Op->Offset);
    OpSize Align = Op->Align;
    MemOffsetType OffsetType = Op->OffsetType;
    uint8_t OffsetScale = Op->OffsetScale;

    // Normal Precision Mode
    switch (Op->StoreSize) {
    case OpSize::i32Bit:
    case OpSize::i64Bit: {
      StackNode = IREmit->_F80CVT(Op->StoreSize, StackNode);
      IREmit->_StoreMemFPR(Op->StoreSize, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }

    case OpSize::f80Bit: {
      Store80BitToMem(Op, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }
    default: ERROR_AND_DIE_FMT("Unsupported x87 size");
    }
  }

  // Performs a store to memory from a value the stack passed in as StackNode.
  // This is the version dealing with the reduced precision case.
  void StoreStackMem_Reduced_Helper(const IRListView& IR, const IROp_StoreStackMem* Op, Ref StackNode) {
    LOGMAN_THROW_A_FMT(ReducedPrecisionMode, "Reduced precision mode expected.");

    Ref AddrNode = IR.GetNode(Op->Addr);
    Ref Offset = IR.GetNode(Op->Offset);
    OpSize Align = Op->Align;
    MemOffsetType OffsetType = Op->OffsetType;
    uint8_t OffsetScale = Op->OffsetScale;

    switch (Op->StoreSize) {
    case OpSize::i32Bit: {
      StackNode = IREmit->_Float_FToF(OpSize::i32Bit, OpSize::i64Bit, StackNode);
      [[fallthrough]];
    }
    case OpSize::i64Bit: {
      IREmit->_StoreMemFPR(Op->StoreSize, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }

    case OpSize::f80Bit: {
      StackNode = IREmit->_F80CVTTo(StackNode, OpSize::i64Bit);
      Store80BitToMem(Op, StackNode, AddrNode, Offset, Align, OffsetType, OffsetScale);
      break;
    }
    default: ERROR_AND_DIE_FMT("Unsupported x87 size");
    }
  }

  // Handles a Unary operation.
  // Takes the op we are handling, the Node for the reduced precision case and the node for the normal case.
  // Depending on the type of Op64, we might need to pass a couple of extra constant arguments, this happens
  // when VFOp64 is true.
  void HandleUnop(IROps Op64, bool VFOp64, IROps Op80);
  struct StackMemberInfo;
  void HandleBinopValue(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, bool MarkDestValid, uint8_t StackOffset,
                        StackMemberInfo& Operand, bool Reverse = false);
  void HandleBinopStack(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, uint8_t StackOffset1, uint8_t StackOffset2,
                        bool Reverse = false);

  // Top Management Helpers
  /// Set the valid tag for Value as valid (if Valid is true), or invalid (if Valid is false).
  void SetX87ValidTag(uint8_t Offset, bool Valid);
  // Generates slow code to load/store a value from an offset from the top of the stack
  StackMemberInfo& StackValueAtOffset_Slow(uint8_t Offset);
  Ref LoadStackValueAtOffset_Slow(uint8_t Offset = 0);
  void StoreStackValueAtOffset_Slow(const StackMemberInfo& Value, uint8_t Offset = 0, bool SetValid = true);
  // Update Top value in slow path for a pop
  void UpdateTopForPop_Slow(bool InvalidateTag = true);
  void UpdateTopForPush_Slow();
  // Synchronizes the current simulated stack with the actual values.
  // Returns a new value for Top, that's synchronized between the simulated stack
  // and the actual FPU stack.
  Ref SynchronizeStackValues();
  // Moves us from the fast to the slow path if ShouldMigrate is true.
  void MigrateToSlowPathIf(bool ShouldMigrate);
  // Top Cache Management
  Ref GetTopWithCache_Slow();
  Ref GetOffsetTopWithCache_Slow(uint8_t Offset, bool Reverse = false);
  Ref GetOffsetTopAddressWithCache_Slow(uint8_t Offset);
  void SetTopWithCache_Slow(Ref Value);
  Ref GetX87ValidTag_Slow(uint8_t Offset);
  // Resets fields to initial values
  void Reset();

  struct StackMemberInfo {
    constexpr StackMemberInfo() = default;
    constexpr StackMemberInfo(Ref Data)
      : StackDataNode(Data) {}
    constexpr StackMemberInfo(Ref Data, Ref Source, OpSize Size)
      : StackDataNode(Data)
      , Source({Size, Source}) {}
    Ref StackDataNode {}; // Reference to the data in the Stack.
                          // This is the source data node in the stack format, possibly converted to 64/80 bits.
                          // Null as long as nothing asked for that format of a value held as one of the two below.
    Ref Host {};          // The value as a host float
    OpSize HostSize {};
    bool Tagged {};    // Whether Host can be a tag
    uint16_t Slots {}; // The slots a tag in Host can name
    bool Wide {};      // Likely to need all 64 bits, so not worth trying as a host float
    Ref Integer {};    // The value as a signed integer
    OpSize IntegerSize {};

    bool IsEmpty() const {
      return !StackDataNode && !Host && !Integer;
    }

    struct StackMemberData final {
      OpSize Size;
      Ref Node;
    };

    static const StackMemberInfo Invalid;

    // Tuple is only valid if we have information about the Source of the Stack Data Node.
    // In it's valid then OpSize is the original source size and Ref is the original source node.
    std::optional<StackMemberData> Source {};
  };

  // StackData, TopCache need to be always properly set to ensure
  // they reflect the current state of the FPU. This sync only makes sense while
  // taking the fast path. Once in the slow path, these don't make sense anymore
  // and we are syncing everything.

  // Index on vector is offset to top value at start of block
  // If slow path is true, then StackData is always empty.
  FixedSizeStack<StackMemberInfo> StackData;

  void InvalidateCaches();
  void InvalidateCachedRegs();

  // The stack format of the block's arithmetic
  enum class ValueFormat {
    Reduced, // Doubles, unchecked
    F80,
    Float,
    Double,
  };
  ValueFormat Format = ValueFormat::F80;

  bool ComputesOnHost() const {
    return Format == ValueFormat::Float || Format == ValueFormat::Double;
  }
  OpSize HostResultSize() const {
    return Format == ValueFormat::Float ? OpSize::i32Bit : OpSize::i64Bit;
  }
  bool CanBeHost(const StackMemberInfo& Value) const {
    return !ReducedPrecisionMode && (Value.Host || (ComputesOnHost() && !Value.Wide));
  }

  StackMemberInfo& StackValue(uint8_t Offset);
  StackMemberInfo DescribeSource(const IRListView& IR, Ref Node);
  Ref GetStackFormat(StackMemberInfo& Value);
  Ref GetHost(StackMemberInfo& Value, uint16_t PinnedSlots = 0);
  uint8_t AllocateSlot(uint16_t PinnedSlots);
  Ref ConstantHost(OpSize Size, uint64_t Bits);
  StackMemberInfo HostResult(Ref Host, OpSize Size, uint16_t Slots) const;
  StackMemberInfo Compute(IROps Op80, StackMemberInfo& A, StackMemberInfo& B);
  Ref Compare(StackMemberInfo& A, StackMemberInfo& B);
  Ref ToInteger(OpSize Size, bool Truncate);

  // Both read modes that the block itself can change
  Ref GetModes();
  Ref GetMayFlush();
  void InvalidateModesIfWritten(const IROp_Header* IROp);
  Ref ModesCache {};
  Ref MayFlushCache {};
  // A memory copy leaves a signalling NaN as it was; after a change of the control word it is quieted as a load does
  bool CopiesMemory = true;

  // Path Migration helper management
  std::optional<StackMemberInfo> MigrateToSlowPath_IfInvalid(uint8_t Offset = 0);
  Ref LoadStackValue(uint8_t Offset = 0);
  void StoreStackValue(const StackMemberInfo& Value, uint8_t Offset = 0, bool SetValid = false);
  void StackPop();

  // Cache for Constants
  // ConstantPoll[i] has IREmit->_Constant(i);
  std::array<Ref, 8> ConstantPool {};
  Ref GetConstant(ssize_t Offset);

  // Cached value for Top
  // If slowpath is false, then TopCache is nullptr.
  bool FlushTopPending = false;
  std::array<bool, 8> FlushValuesPending {};
  bool FlushValidPending = false;
  void FlushCachedRegs();

  Ref GetFTW();

  Ref FTWCached {};
  std::array<Ref, 8> TopOffsetCache {};
  std::array<Ref, 8> TopOffsetAddressCache {};
  std::array<StackMemberInfo, 8> TopValueCache {};
  std::array<StackSlot, 8> TopValidCache {};

  // Are we on the slow path?
  // Once we enter the slow path, we never come out.
  // This just simplifies the code atm. If there's a need to return to the fast path in the future
  // we can implement that but I would expect that there would be very few cases where that's necessary.
  // On the slow path TopCache is always the last obtained version of top.
  // TopOffset is ignored
  bool SlowPath = false;

  // Keeping IREmitter not to pass arguments around
  IREmitter* IREmit = nullptr;
};

inline const X87StackOptimization::StackMemberInfo X87StackOptimization::StackMemberInfo::Invalid {nullptr};

inline void X87StackOptimization::InvalidateCaches() {
  InvalidateCachedRegs();
  ConstantPool.fill(nullptr);
}

inline void X87StackOptimization::InvalidateCachedRegs() {
  FlushCachedRegs();
  FTWCached = {};
  TopOffsetCache.fill(nullptr);
  TopOffsetAddressCache.fill(nullptr);
  TopValueCache.fill({});
  TopValidCache.fill(StackSlot::UNUSED);
}

inline void X87StackOptimization::Reset() {
  SlowPath = false;
  StackData.clear();
  InvalidateCaches();
  ModesCache = {};
  MayFlushCache = {};
  CopiesMemory = true;
}

inline Ref X87StackOptimization::GetConstant(ssize_t Offset) {
  if (Offset < 0 || Offset >= X87StackOptimization::ConstantPool.size()) {
    // not dealt by pool
    return IREmit->_Constant(Offset);
  }
  if (ConstantPool[Offset] == nullptr) {

    ConstantPool[Offset] = IREmit->_Constant(Offset);
  }
  return ConstantPool[Offset];
}

inline void X87StackOptimization::MigrateToSlowPathIf(bool ShouldMigrate) {
  if (ShouldMigrate && !SlowPath) {
    SynchronizeStackValues();
    StackData.clear();
    SlowPath = true;
  }
}

inline Ref X87StackOptimization::GetTopWithCache_Slow() {
  if (!TopOffsetCache[0]) {
    TopOffsetCache[0] = IREmit->_LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
  }
  return TopOffsetCache[0];
}

inline Ref X87StackOptimization::GetOffsetTopWithCache_Slow(uint8_t Offset, bool Reverse) {
  if (Reverse) {
    Offset = 8 - Offset;
  }

  Offset &= 7;

  if (TopOffsetCache[Offset]) {
    return TopOffsetCache[Offset];
  }

  auto* OffsetTop = GetTopWithCache_Slow();
  if (Offset != 0) {
    OffsetTop = IREmit->_And(OpSize::i32Bit, IREmit->Add(OpSize::i32Bit, OffsetTop, Offset), GetConstant(7));
    // GetTopWithCache_Slow already sets the cache so we don't need to set it here for offset == 0
    TopOffsetCache[Offset] = OffsetTop;
  }

  return OffsetTop;
}

inline Ref X87StackOptimization::GetOffsetTopAddressWithCache_Slow(uint8_t Offset) {
  if (TopOffsetAddressCache[Offset]) {
    return TopOffsetAddressCache[Offset];
  }

  Ref OffsetRef = GetOffsetTopWithCache_Slow(Offset);
  TopOffsetAddressCache[Offset] = IREmit->_FormContextAddress(OpSize::i64Bit, OffsetRef, 16);

  return TopOffsetAddressCache[Offset];
}

inline void X87StackOptimization::SetTopWithCache_Slow(Ref Value) {
  InvalidateCachedRegs();
  TopOffsetCache[0] = Value;
  FlushTopPending = true;
}

inline Ref X87StackOptimization::GetFTW() {
  if (!FTWCached) {
    FTWCached = IREmit->_LoadContextGPR(OpSize::i8Bit, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
  }
  return FTWCached;
}

inline void X87StackOptimization::SetX87ValidTag(uint8_t Offset, bool Valid) {
  TopValidCache[Offset] = Valid ? StackSlot::VALID : StackSlot::INVALID;
  FlushValidPending = true;
}

inline Ref X87StackOptimization::GetX87ValidTag_Slow(uint8_t Offset) {
  switch (TopValidCache[Offset]) {
  case StackSlot::UNUSED:
    return IREmit->_And(OpSize::i32Bit, IREmit->_Lshr(OpSize::i32Bit, GetFTW(), GetOffsetTopWithCache_Slow(Offset)), GetConstant(1));
  case StackSlot::INVALID: return GetConstant(0);
  case StackSlot::VALID: return GetConstant(1);
  }
}

inline X87StackOptimization::StackMemberInfo& X87StackOptimization::StackValueAtOffset_Slow(uint8_t Offset) {
  OrderedNode* TopOffsetAddress = GetOffsetTopAddressWithCache_Slow(Offset);
  auto Size = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  if (TopValueCache[Offset].IsEmpty()) {
    TopValueCache[Offset] =
      StackMemberInfo {IREmit->_LoadMemFPR(Size, TopOffsetAddress, IREmit->_InlineConstant(MMBaseOffset()), Size, MemOffsetType::SXTX, 1)};
  }
  return TopValueCache[Offset];
}

inline Ref X87StackOptimization::LoadStackValueAtOffset_Slow(uint8_t Offset) {
  return GetStackFormat(StackValueAtOffset_Slow(Offset));
}

inline void X87StackOptimization::StoreStackValueAtOffset_Slow(const StackMemberInfo& Value, uint8_t Offset, bool SetValid) {
  TopValueCache[Offset] = Value;
  FlushValuesPending[Offset] = true;
  // mark it valid
  // In some cases we might already know it has been previously set as valid so we don't need to do it again
  if (SetValid) {
    SetX87ValidTag(Offset, true);
  }
}

inline Ref X87StackOptimization::RotateRight8(uint32_t V, Ref Amount) {
  return IREmit->_Lshr(OpSize::i32Bit, GetConstant(V | (V << 8)), Amount);
}

inline std::optional<X87StackOptimization::StackMemberInfo> X87StackOptimization::MigrateToSlowPath_IfInvalid(uint8_t Offset) {
  const auto& [Valid, StackMember] = StackData.top(Offset);
  MigrateToSlowPathIf(Valid != StackSlot::VALID);
  if (Valid == StackSlot::VALID) {
    return StackMember;
  }
  return {};
}

// The value itself, for an operation that reads it in whichever format; moves to the slow path if it has to.
// Asking for a second one can move the first.
inline X87StackOptimization::StackMemberInfo& X87StackOptimization::StackValue(uint8_t Offset) {
  MigrateToSlowPathIf(!SlowPath && !StackData.isValid(Offset));
  return SlowPath ? StackValueAtOffset_Slow(Offset) : StackData.at(Offset);
}

inline Ref X87StackOptimization::LoadStackValue(uint8_t Offset) {
  return GetStackFormat(StackValue(Offset));
}

inline void X87StackOptimization::StoreStackValue(const StackMemberInfo& Value, uint8_t Offset, bool SetValid) {
  if (SlowPath) {
    StoreStackValueAtOffset_Slow(Value, Offset, SetValid);
  } else {
    StackData.setTop(Value, Offset);
  }
}

inline void X87StackOptimization::StackPop() {
  if (SlowPath) {
    UpdateTopForPop_Slow();
  } else {
    StackData.pop();
  }
}

// What is known of an 80-bit node: a converted float or integer is worked on as it was
X87StackOptimization::StackMemberInfo X87StackOptimization::DescribeSource(const IRListView& IR, Ref Node) {
  if (ReducedPrecisionMode) {
    return {Node};
  }

  StackMemberInfo Value {};
  const auto* IROp = IR.GetOp<IROp_Header>(Node);
  switch (IROp->Op) {
  case OP_F80CVTTO: {
    const auto* Op = IROp->C<IROp_F80CVTTo>();
    Value.Host = IR.GetNode(Op->X80Src);
    Value.HostSize = Op->SrcSize;
    return Value;
  }
  case OP_F80CVTTOINT: {
    const auto* Op = IROp->C<IROp_F80CVTToInt>();
    Value.Integer = IR.GetNode(Op->Src);
    Value.IntegerSize = Op->SrcSize;
    return Value;
  }
  case OP_F80FROMINT: {
    const auto* Op = IROp->C<IROp_F80FromInt>();
    Value.Integer = IR.GetNode(Op->Src);
    Value.IntegerSize = Op->SrcSize;
    return Value;
  }
  case OP_LOADNAMEDVECTORCONSTANT: {
    const auto Constant = IROp->C<IROp_LoadNamedVectorConstant>()->Constant;
    const bool IsOne = Constant == NamedVectorConstant::NAMED_VECTOR_X87_ONE;
    if (IsOne || Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
      if (ComputesOnHost()) {
        const auto Size = HostResultSize();
        Value = HostResult(ConstantHost(Size, !IsOne ? 0 : Size == OpSize::i32Bit ? 0x3F80'0000 : 0x3FF0'0000'0000'0000), Size, 0);
      }
    } else {
      Value.Wide = true;
    }
    break;
  }
  default: break;
  }
  Value.StackDataNode = Node;
  return Value;
}

inline Ref X87StackOptimization::ConstantHost(OpSize Size, uint64_t Bits) {
  return IREmit->_VCastFromGPR(Size, Size, GetConstant(Bits));
}

inline X87StackOptimization::StackMemberInfo X87StackOptimization::HostResult(Ref Host, OpSize Size, uint16_t Slots) const {
  StackMemberInfo Value {};
  Value.Host = Host;
  Value.HostSize = Size;
  Value.Tagged = true;
  Value.Slots = Slots;
  return Value;
}

Ref X87StackOptimization::GetStackFormat(StackMemberInfo& Value) {
  if (!Value.StackDataNode) {
    if (Value.Integer) {
      Value.StackDataNode = IREmit->_F80FromInt(Value.Integer, Value.IntegerSize);
    } else {
      Value.StackDataNode = IREmit->_X87Box(Value.Host, Value.HostSize, Value.Tagged);
    }
  }
  return Value.StackDataNode;
}

Ref X87StackOptimization::GetHost(StackMemberInfo& Value, uint16_t PinnedSlots) {
  if (Value.Host) {
    return Value.Host;
  }
  Value.Tagged = true;
  if (Value.Integer) {
    // Only an integer of 64 bits can be more than a double holds
    const bool NeedsSlot = Value.IntegerSize == OpSize::i64Bit;
    const uint8_t Slot = NeedsSlot ? AllocateSlot(PinnedSlots) : 0;
    Value.HostSize = OpSize::i64Bit;
    Value.Host = IREmit->_X87FromInt(Value.Integer, Value.IntegerSize, Slot);
    Value.Slots = NeedsSlot ? 1U << Slot : 0;
  } else {
    const uint8_t Slot = AllocateSlot(PinnedSlots);
    Value.HostSize = HostResultSize();
    Value.Host = IREmit->_X87Unbox(Value.HostSize, Value.StackDataNode, Slot);
    Value.Slots = 1U << Slot;
  }
  return Value.Host;
}

// A slot no value on the stack can name
uint8_t X87StackOptimization::AllocateSlot(uint16_t PinnedSlots) {
  const auto ForEach = [this](auto&& Function) {
    if (SlowPath) {
      for (auto& Value : TopValueCache) {
        Function(Value);
      }
    } else {
      for (size_t i = 0; i < StackData.size; i++) {
        if (StackData.isValid(i)) {
          Function(StackData.at(i));
        }
      }
    }
  };
  const auto GetFree = [&] {
    uint16_t Used = PinnedSlots;
    ForEach([&](const StackMemberInfo& Value) { Used |= Value.Slots; });
    return static_cast<uint16_t>(~Used);
  };
  static_assert(Core::CpuStateFrame::NUM_X87_SLOTS == 16);

  auto Free = GetFree();
  if (!Free) {
    // Eight values with a slot each always leave some
    ForEach([&](StackMemberInfo& Value) {
      if (std::popcount(Value.Slots) > 1 && !(Value.Slots & PinnedSlots)) {
        Value = StackMemberInfo {GetStackFormat(Value)};
      }
    });
    Free = GetFree();
  }
  LOGMAN_THROW_A_FMT(Free != 0, "Out of x87 slots");
  return std::countr_zero(Free);
}

inline Ref X87StackOptimization::GetModes() {
  if (!ModesCache) {
    ModesCache = IREmit->_X87Modes(Format == ValueFormat::Float ? 0 : Format == ValueFormat::Double ? 2 : 0xFF);
  }
  return ModesCache;
}

inline Ref X87StackOptimization::GetMayFlush() {
  if (!MayFlushCache) {
    MayFlushCache = IREmit->_X87MayFlush();
  }
  return MayFlushCache;
}

void X87StackOptimization::InvalidateModesIfWritten(const IROp_Header* IROp) {
  switch (IROp->Op) {
  case OP_STORECONTEXT:
    if (IROp->C<IROp_StoreContext>()->Offset != offsetof(FEXCore::Core::CPUState, FCW)) {
      return;
    }
    CopiesMemory = false;
    break;
  case OP_SETROUNDINGMODE:
  case OP_PUSHROUNDINGMODE:
  case OP_POPROUNDINGMODE:
  case OP_SYSCALL:
  case OP_THUNK: break;
  default: return;
  }
  ModesCache = {};
  MayFlushCache = {};
}

// An operation of two operands, or of one given twice. Both must be loaded and stay where they are.
X87StackOptimization::StackMemberInfo X87StackOptimization::Compute(IROps Op80, StackMemberInfo& A, StackMemberInfo& B) {
  const auto Handler = [&]() -> std::optional<Core::X87HandlerIndex> {
    switch (Op80) {
    case OP_F80ADD: return Core::X87HANDLER_ADD;
    case OP_F80SUB: return Core::X87HANDLER_SUB;
    case OP_F80MUL: return Core::X87HANDLER_MUL;
    case OP_F80DIV: return Core::X87HANDLER_DIV;
    case OP_F80SQRT: return Core::X87HANDLER_SQRT;
    default: return std::nullopt;
    }
  }();

  if (Handler && ComputesOnHost() && CanBeHost(A) && CanBeHost(B)) {
    GetHost(A);
    GetHost(B, A.Slots);
    const auto Size = HostResultSize();
    const auto Slot = AllocateSlot(A.Slots | B.Slots);

    // A flushed operand shows in the result, except in a sum of doubles that a float's denormal can still change
    const auto IsMemoryFloat = [](const StackMemberInfo& Value) {
      return Value.HostSize == OpSize::i32Bit && !Value.Tagged;
    };
    const bool InDouble = Size == OpSize::i64Bit || A.HostSize == OpSize::i64Bit || B.HostSize == OpSize::i64Bit;
    const bool IsSum = *Handler == Core::X87HANDLER_ADD || *Handler == Core::X87HANDLER_SUB;
    Ref MayFlush = InDouble && IsSum && (IsMemoryFloat(A) || IsMemoryFloat(B)) ? GetMayFlush() : IREmit->Invalid();
    Ref Modes = GetModes();
    return HostResult(IREmit->_X87Arith(Size, A.Host, B.Host, Modes, MayFlush, *Handler, A.HostSize, A.Tagged, B.HostSize, B.Tagged, Slot),
                      Size, 1U << Slot);
  }

  StackMemberInfo Result {};
  Ref DataA = GetStackFormat(A);
  if (Op80 == OP_F80SQRT) {
    Result.StackDataNode = IREmit->_F80SQRT(DataA);
  } else {
    Ref DataB = GetStackFormat(B);
    DeriveOp(Result.StackDataNode, Op80, IREmit->_F80Add(DataA, DataB));
    Result.Wide = Op80 == OP_F80ATAN || Op80 == OP_F80FYL2X || Op80 == OP_F80FYL2XP1;
  }
  return Result;
}

// F80Cmp's flags
Ref X87StackOptimization::Compare(StackMemberInfo& A, StackMemberInfo& B) {
  if (CanBeHost(A) && CanBeHost(B)) {
    GetHost(A);
    GetHost(B, A.Slots);
    Ref MayFlush = !A.Tagged || !B.Tagged ? GetMayFlush() : IREmit->Invalid();
    return IREmit->_X87Compare(A.Host, B.Host, MayFlush, A.HostSize, A.Tagged, B.HostSize, B.Tagged);
  }
  Ref DataA = GetStackFormat(A);
  Ref DataB = GetStackFormat(B);
  return ReducedPrecisionMode ? Ref(IREmit->_FCmp(OpSize::i64Bit, DataA, DataB)) : Ref(IREmit->_F80Cmp(DataA, DataB));
}

Ref X87StackOptimization::ToInteger(OpSize Size, bool Truncate) {
  auto& Value = StackValue(0);
  if (CanBeHost(Value)) {
    GetHost(Value);
    return IREmit->_X87ToInt(Size, Value.Host, Value.HostSize, Value.Tagged, Truncate);
  }

  Ref Data = GetStackFormat(Value);
  if (Size == OpSize::i16Bit) {
    // F80CVTInt doesn't detect 16-bit overflow: at an exponent of 2^15 or more, special values included, it is invalid
    constexpr uint32_t InvalidFlag = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_IE_LOC;
    Ref Upper = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Data, 1);
    Ref Exponent = IREmit->_And(OpSize::i32Bit, Upper, GetConstant(0x7fff));
    Ref Room = IREmit->_Sub(OpSize::i32Bit, GetConstant(0x400d), Exponent);
    Ref Overflow = IREmit->_Lshr(OpSize::i32Bit, Room, GetConstant(31));
    // The exception flags are sticky
    Ref Previous = IREmit->_LoadContextGPR(OpSize::i8Bit, InvalidFlag);
    IREmit->_StoreContextGPR(OpSize::i8Bit, IREmit->_Or(OpSize::i32Bit, Previous, Overflow), InvalidFlag);
  }
  return IREmit->_F80CVTInt(Size, Data, Truncate);
}

void X87StackOptimization::HandleUnop(IROps Op64, bool VFOp64, IROps Op80) {
  auto& Operand = StackValue(0);

  if (ReducedPrecisionMode) {
    Ref St0 = GetStackFormat(Operand);
    Ref Value {};
    if (VFOp64) {
      DeriveOp(Value, Op64, IREmit->_VFSqrt(OpSize::i64Bit, OpSize::i64Bit, St0));
    } else {
      DeriveOp(Value, Op64, IREmit->_F64SIN(St0));
    }
    StoreStackValue(StackMemberInfo {Value});
    return;
  }

  if (Op80 == OP_F80SQRT) {
    StoreStackValue(Compute(Op80, Operand, Operand));
    return;
  }

  StackMemberInfo Result {};
  DeriveOp(Result.StackDataNode, Op80, IREmit->_F80SIN(GetStackFormat(Operand)));
  Result.Wide = true;
  StoreStackValue(Result);
}


void X87StackOptimization::HandleBinopValue(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, bool MarkDestValid,
                                            uint8_t StackOffset, StackMemberInfo& Operand, bool Reverse) {
  LOGMAN_THROW_A_FMT(!Reverse || VFOp64, "There are no reverse operations using non VFOp64 ops");
  auto& Value = StackValue(StackOffset);

  StackMemberInfo Result {};
  if (ReducedPrecisionMode) {
    Ref StackNode = GetStackFormat(Value);
    Ref ValueNode = GetStackFormat(Operand);
    Ref Node = {};
    if (Reverse) {
      DeriveOp(Node, Op64, IREmit->_VFAdd(OpSize::i64Bit, OpSize::i64Bit, ValueNode, StackNode));
    } else {
      if (VFOp64) {
        DeriveOp(Node, Op64, IREmit->_VFAdd(OpSize::i64Bit, OpSize::i64Bit, StackNode, ValueNode));
      } else {
        DeriveOp(Node, Op64, IREmit->_F64FPREM(StackNode, ValueNode));
      }
    }
    Result = StackMemberInfo {Node};
  } else {
    Result = Reverse ? Compute(Op80, Operand, Value) : Compute(Op80, Value, Operand);
  }

  StoreStackValue(Result, DestStackOffset, MarkDestValid && StackOffset != DestStackOffset);
}

void X87StackOptimization::HandleBinopStack(IROps Op64, bool VFOp64, IROps Op80, uint8_t DestStackOffset, uint8_t StackOffset1,
                                            uint8_t StackOffset2, bool Reverse) {
  // Loading either can move both to the slow path
  StackValue(StackOffset2);
  StackValue(StackOffset1);
  HandleBinopValue(Op64, VFOp64, Op80, DestStackOffset, StackOffset2 != DestStackOffset, StackOffset1, StackValue(StackOffset2), Reverse);
}

inline void X87StackOptimization::UpdateTopForPop_Slow(bool InvalidateTag) {
  const auto PopContainer = [](auto& container) {
    const auto begin = std::begin(container);
    std::rotate(begin, std::next(begin), std::end(container));
  };

  if (InvalidateTag) {
    SetX87ValidTag(0, false);
  }

  // Pop the top of the x87 stack
  GetOffsetTopWithCache_Slow(1);
  PopContainer(TopOffsetCache);
  PopContainer(TopOffsetAddressCache);
  PopContainer(TopValueCache);
  PopContainer(FlushValuesPending);
  PopContainer(TopValidCache);
  FlushTopPending = true;
}

inline void X87StackOptimization::UpdateTopForPush_Slow() {
  const auto PushContainer = [](auto& container) {
    const auto end = std::end(container);
    std::rotate(std::begin(container), std::prev(end), end);
  };

  // Push the top of the x87 stack
  GetOffsetTopWithCache_Slow(1, true);
  PushContainer(TopOffsetCache);
  PushContainer(TopOffsetAddressCache);
  PushContainer(TopValueCache);
  PushContainer(FlushValuesPending);
  PushContainer(TopValidCache);
  FlushTopPending = true;
}

void X87StackOptimization::FlushCachedRegs() {
  if (FlushTopPending) {
    IREmit->_StoreContextGPR(OpSize::i8Bit, TopOffsetCache[0], offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
    FlushTopPending = false;
  }

  auto Size = ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit;
  for (size_t i = 0; i < FlushValuesPending.size(); i++) {
    if (FlushValuesPending[i]) {
      OrderedNode* TopOffsetAddress = GetOffsetTopAddressWithCache_Slow(i);
      IREmit->_StoreMemFPR(Size, GetStackFormat(TopValueCache[i]), TopOffsetAddress, IREmit->_InlineConstant(MMBaseOffset()), Size,
                           MemOffsetType::SXTX, 1);
      // store
      FlushValuesPending[i] = false;
    }
  }

  if (FlushValidPending) {
    uint8_t ValidMask = 0;
    uint8_t InvalidMask = 0;
    for (auto It = TopValidCache.rbegin(); It != TopValidCache.rend(); It++) {
      ValidMask <<= 1;
      InvalidMask <<= 1;
      if (*It == StackSlot::VALID) {
        ValidMask |= 1;
      } else if (*It == StackSlot::INVALID) {
        InvalidMask |= 1;
      }
    }

    if (ValidMask || InvalidMask) {
      Ref NewFTW = [&]() {
        if (ValidMask == 0xff || InvalidMask == 0xff) {
          // If InvalidMask == 0xff then ValidMask = 0
          return GetConstant(ValidMask);
        } else {
          Ref NewFTW = GetFTW();
          Ref RotAmount {};
          if (std::popcount(ValidMask) == 1) {
            uint8_t BitIdx = std::countr_zero(ValidMask);
            Ref RegMask = IREmit->_Lshl(OpSize::i32Bit, GetConstant(1), GetOffsetTopWithCache_Slow(BitIdx));
            NewFTW = IREmit->_Or(OpSize::i32Bit, NewFTW, RegMask);
          } else if (ValidMask) {
            RotAmount = IREmit->_Sub(OpSize::i32Bit, GetConstant(8), GetTopWithCache_Slow());
            // perform a rotate right on mask by top
            NewFTW = IREmit->_Or(OpSize::i32Bit, NewFTW, RotateRight8(ValidMask, RotAmount));
          }

          if (std::popcount(InvalidMask) == 1) {
            uint8_t BitIdx = std::countr_zero(InvalidMask);
            Ref RegMask = IREmit->_Lshl(OpSize::i32Bit, GetConstant(1), GetOffsetTopWithCache_Slow(BitIdx));
            NewFTW = IREmit->_Andn(OpSize::i32Bit, NewFTW, RegMask);
          } else if (InvalidMask) {
            if (!RotAmount) {
              RotAmount = IREmit->_Sub(OpSize::i32Bit, GetConstant(8), GetTopWithCache_Slow());
            }
            NewFTW = IREmit->_Andn(OpSize::i32Bit, NewFTW, RotateRight8(InvalidMask, RotAmount));
          }
          return NewFTW;
        }
      }();

      IREmit->_StoreContextGPR(OpSize::i8Bit, NewFTW, offsetof(FEXCore::Core::CPUState, AbridgedFTW));
      FTWCached = NewFTW;
    }

    FlushValidPending = false;
  }
}

// We synchronize stack values in a few occasions but one of the most important of those,
// is when we move from fast to a slow path and need to make sure that the context is properly
// written.
Ref X87StackOptimization::SynchronizeStackValues() {
  if (SlowPath) {
    return GetTopWithCache_Slow();
  }

  // Store new top which is now the original top minus recorded top offset
  // Careful with underflow wraparound.
  const auto TopOffset = StackData.TopOffset;

  if (TopOffset != 0) {
    Ref NewTop = GetOffsetTopWithCache_Slow(TopOffset, true);
    SetTopWithCache_Slow(NewTop);
  }
  StackData.TopOffset = 0;

  // Before leaving we need to write the current values in the stack to
  // context so that the values are correct. Copy SourceDataNode in the
  // stack to the respective mmX register.
  Ref TopValue = GetTopWithCache_Slow();
  for (size_t i = 0; i < StackData.size; ++i) {
    const auto& [Valid, StackMember] = StackData.top(i);

    if (Valid == StackSlot::VALID) {
      StoreStackValueAtOffset_Slow(StackMember, i, false);
    }
  }
  { // Set valid tags
    uint8_t ValidMask = StackData.getValidMask();
    uint8_t InvalidMask = StackData.getInvalidMask();
    for (auto& Elem : TopValidCache) {
      Elem = (ValidMask & 1) ? StackSlot::VALID : ((InvalidMask & 1) ? StackSlot::INVALID : StackSlot::UNUSED);

      ValidMask >>= 1;
      InvalidMask >>= 1;
    }
    FlushValidPending = true;
  }

  return TopValue;
}

void X87StackOptimization::Run(IREmitter* Emit) {
  FEXCORE_PROFILE_SCOPED("PassManager::x87StackOpt");

  auto CurrentIR = Emit->ViewIR();
  auto* HeaderOp = CurrentIR.GetHeader();
  LOGMAN_THROW_A_FMT(HeaderOp->Header.Op == OP_IRHEADER, "First op wasn't IRHeader");

  if (!HeaderOp->HasX87) {
    // If there is no x87 in this, just early exit.
    return;
  }

  // Initialize IREmit member
  IREmit = Emit;

  if (ReducedPrecisionMode) {
    Format = ValueFormat::Reduced;
  } else {
    switch (HeaderOp->X87Precision) {
    case 0: Format = ValueFormat::Float; break;
    case 2: Format = ValueFormat::Double; break;
    default: Format = ValueFormat::F80; break;
    }
  }

  // Run optimization proper
  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    auto BlockIROp = BlockHeader->CW<FEXCore::IR::IROp_CodeBlock>();
    // Each time we deal with a new block we need to start over.
    // The optimization should run per-block
    Reset();

    IREmit->SetCurrentCodeBlock(BlockNode);
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
      if (!LoweredX87(IROp->Op)) {
        InvalidateModesIfWritten(IROp);
        continue;
      }
      IREmit->SetWriteCursor(CodeNode);
      switch (IROp->Op) {
      case OP_F80ADDSTACK: {
        const auto* Op = IROp->C<IROp_F80AddStack>();
        HandleBinopStack(OP_VFADD, true, OP_F80ADD, Op->SrcStack1, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80SUBSTACK: {
        const auto* Op = IROp->C<IROp_F80SubStack>();
        HandleBinopStack(OP_VFSUB, true, OP_F80SUB, Op->DstStack, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80MULSTACK: {
        const auto* Op = IROp->C<IROp_F80MulStack>();
        HandleBinopStack(OP_VFMUL, true, OP_F80MUL, Op->SrcStack1, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80DIVSTACK: {
        const auto* Op = IROp->C<IROp_F80DivStack>();
        HandleBinopStack(OP_VFDIV, true, OP_F80DIV, Op->DstStack, Op->SrcStack1, Op->SrcStack2);
        break;
      }

      case OP_F80FPREMSTACK: {
        HandleBinopStack(OP_F64FPREM, false, OP_F80FPREM, 0, 0, 1);
        break;
      }

      case OP_F80FPREM1STACK: {
        HandleBinopStack(OP_F64FPREM1, false, OP_F80FPREM1, 0, 0, 1);
        break;
      }

      case OP_F80SCALESTACK: {
        HandleBinopStack(OP_F64SCALE, false, OP_F80SCALE, 0, 0, 1);
        break;
      }

      case OP_F80FYL2XSTACK: {
        HandleBinopStack(OP_F64FYL2X, false, OP_F80FYL2X, 1, 0, 1);
        StackPop();
        break;
      }

      case OP_F80FYL2XP1STACK: {
        HandleBinopStack(OP_F64FYL2XP1, false, OP_F80FYL2XP1, 1, 0, 1);
        StackPop();
        break;
      }

      case OP_F80ATANSTACK: {
        HandleBinopStack(OP_F64ATAN, false, OP_F80ATAN, 1, 1, 0);
        StackPop();
        break;
      }

      case OP_F80ADDVALUE: {
        const auto* Op = IROp->C<IROp_F80AddValue>();
        auto Operand = DescribeSource(CurrentIR, CurrentIR.GetNode(Op->X80Src));
        HandleBinopValue(OP_VFADD, true, OP_F80ADD, 0, true, Op->SrcStack, Operand);
        break;
      }

      case OP_F80SUBRVALUE:
      case OP_F80SUBVALUE: {
        const auto* Op = IROp->C<IROp_F80SubValue>();
        auto Operand = DescribeSource(CurrentIR, CurrentIR.GetNode(Op->X80Src));
        HandleBinopValue(OP_VFSUB, true, OP_F80SUB, 0, true, Op->SrcStack, Operand, IROp->Op == OP_F80SUBRVALUE);
        break;
      }

      case OP_F80DIVRVALUE:
      case OP_F80DIVVALUE: {
        const auto* Op = IROp->C<IROp_F80DivValue>();
        auto Operand = DescribeSource(CurrentIR, CurrentIR.GetNode(Op->X80Src));
        HandleBinopValue(OP_VFDIV, true, OP_F80DIV, 0, true, Op->SrcStack, Operand, IROp->Op == OP_F80DIVRVALUE);
        break;
      }

      case OP_F80MULVALUE: {
        const auto* Op = IROp->C<IROp_F80MulValue>();
        auto Operand = DescribeSource(CurrentIR, CurrentIR.GetNode(Op->X80Src));
        HandleBinopValue(OP_VFMUL, true, OP_F80MUL, 0, true, Op->SrcStack, Operand);
        break;
      }

      case OP_F80SQRTSTACK: {
        HandleUnop(OP_VFSQRT, true, OP_F80SQRT);
        break;
      }

      case OP_F80SINSTACK: {
        HandleUnop(OP_F64SIN, false, OP_F80SIN);
        break;
      }

      case OP_F80COSSTACK: {
        HandleUnop(OP_F64COS, false, OP_F80COS);
        break;
      }

      case OP_F80F2XM1STACK: {
        HandleUnop(OP_F64F2XM1, false, OP_F80F2XM1);
        break;
      }


      case OP_F80PTANSTACK: {
        HandleUnop(OP_F64TAN, false, OP_F80TAN);
        Ref OneConst {};
        if (ReducedPrecisionMode) {
          OneConst = IREmit->_VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, GetConstant(0x3FF0000000000000));
        } else {
          OneConst = IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_X87_ONE);
        }

        const auto One = DescribeSource(CurrentIR, OneConst);
        if (SlowPath) {
          UpdateTopForPush_Slow();
          StoreStackValueAtOffset_Slow(One);
        } else {
          StackData.push(One);
        }
        break;
      }

      case OP_F80SINCOSSTACK: {
        Ref St0 = LoadStackValue();

        Ref SinValue {};
        Ref CosValue {};

        if (ReducedPrecisionMode) {
          SinValue = IREmit->_F64SIN(St0);
          CosValue = IREmit->_F64COS(St0);
        }
#ifdef VIXL_SIMULATOR
        else if (DisableVixlIndirectCalls() == 0) {
          SinValue = IREmit->_F80SIN(St0);
          CosValue = IREmit->_F80COS(St0);
        }
#endif
        else {
          SinValue = IREmit->_AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
          CosValue = IREmit->_AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
          IREmit->_F80SINCOS(St0, SinValue, CosValue);
        }

        // Push values
        StackMemberInfo Sin {SinValue}, Cos {CosValue};
        Sin.Wide = Cos.Wide = true;
        if (SlowPath) {
          StoreStackValueAtOffset_Slow(Sin, 0, false);
          UpdateTopForPush_Slow();
          StoreStackValueAtOffset_Slow(Cos, 0, true);
        } else {
          StackData.setTop(Sin);
          StackData.push(Cos);
        }
        break;
      }

      case OP_INITSTACK: {
        StackData.clear();
        InvalidateCachedRegs();
        break;
      }

      case OP_INVALIDATESTACK: {
        const auto* Op = IROp->C<IROp_ReadStackValue>();
        auto Offset = Op->StackLocation;

        if (Offset != 0xff) { // invalidate single offset
          if (SlowPath) {
            SetX87ValidTag(Offset, false);
          } else {
            StackData.setTagInvalid(Offset);
          }
        } else { // invalidate all
          if (SlowPath) {
            TopValidCache.fill(StackSlot::INVALID);
            FlushValidPending = true;
          } else {
            for (size_t i = 0; i < StackData.size; i++) {
              StackData.setTagInvalid(i);
            }
          }
        }
        break;
      }

      case OP_PUSHSTACK: {
        const auto* Op = IROp->C<IROp_PushStack>();
        auto Value = DescribeSource(CurrentIR, CurrentIR.GetNode(Op->X80Src));

        if (SlowPath) {
          UpdateTopForPush_Slow();
          StoreStackValueAtOffset_Slow(Value);
        } else {
          if (!Op->OriginalValue.IsInvalid()) {
            Value.Source = {Op->LoadSize, CurrentIR.GetNode(Op->OriginalValue)};
          }
          StackData.push(Value);
        }
        break;
      }

      case OP_COPYPUSHSTACK: {
        const auto* Op = IROp->C<IROp_CopyPushStack>();
        auto Offset = Op->StackLocation;
        auto Value = MigrateToSlowPath_IfInvalid(Offset);

        if (SlowPath) {
          const auto Copied = StackValueAtOffset_Slow(Offset);
          UpdateTopForPush_Slow();
          StoreStackValueAtOffset_Slow(Copied);
        } else {
          StackData.push(*Value);
        }
        break;
      }

      case OP_READSTACKVALUE: {
        const auto* Op = IROp->C<IROp_ReadStackValue>();
        auto Offset = Op->StackLocation;
        Ref NewValue = LoadStackValue(Offset);

        IREmit->ReplaceUsesWithAfter(CodeNode, NewValue, CodeNode);
        break;
      }

      case OP_STACKVALIDTAG: {
        // Returns 0 if value is valid and 1 otherwise.
        const auto* Op = IROp->C<IROp_StackValidTag>();
        auto Offset = Op->StackLocation;
        auto Value = MigrateToSlowPath_IfInvalid(Offset);

        Ref Tag {};
        if (SlowPath) {
          Tag = GetX87ValidTag_Slow(Offset);
        } else {
          Tag = Value ? GetConstant(1) : GetConstant(0);
        }

        IREmit->ReplaceUsesWithAfter(CodeNode, Tag, CodeNode);
        break;
      }

      case OP_STORESTACKMEM: {
        const auto* Op = IROp->C<IROp_StoreStackMem>();
        const auto& Value = MigrateToSlowPath_IfInvalid();
        Ref AddrNode = CurrentIR.GetNode(Op->Addr);
        Ref Offset = CurrentIR.GetNode(Op->Offset);
        OpSize Align = Op->Align;
        MemOffsetType OffsetType = Op->OffsetType;
        uint8_t OffsetScale = Op->OffsetScale;

        // On the fast path we can optimize memory copies.
        // If we are doing:
        // fld dword [rax]
        // fst dword [rbx]
        // We can optimize this to:
        // ldr w2, [x0]
        // str w2, [x1]
        // or similar. As long as the source size and dest size are one and the same.
        // This will avoid any conversions between source and stack element size and conversion back.
        OpSize StoreSize = Op->StoreSize;
        LOGMAN_THROW_A_FMT(Op->StoreSize == OpSize::i32Bit || Op->StoreSize == OpSize::i64Bit || Op->StoreSize == OpSize::f80Bit,
                           "Invalid store size in x87 store stack mem");
        if (!SlowPath && CopiesMemory && Value->Source && Value->Source->Size == StoreSize) {
          Ref SourceValue = Value->Source->Node;
          if (Op->StoreSize == OpSize::f80Bit) {
            Store80BitToMem(Op, SourceValue, AddrNode, Offset, Align, OffsetType, OffsetScale);
          } else {
            IREmit->_StoreMemFPR(StoreSize, SourceValue, AddrNode, Offset, Align, OffsetType, OffsetScale);
          }
          break;
        }

        auto& Stored = StackValue(0);
        if (ReducedPrecisionMode) {
          StoreStackMem_Reduced_Helper(CurrentIR, Op, GetStackFormat(Stored));
          break;
        }

        if (StoreSize != OpSize::f80Bit && CanBeHost(Stored)) {
          GetHost(Stored);
          const bool Widens = Stored.HostSize == OpSize::i32Bit && StoreSize == OpSize::i64Bit;
          const bool Narrows = Stored.HostSize == OpSize::i64Bit && StoreSize == OpSize::i32Bit;
          Ref Modes = Narrows ? GetModes() : IREmit->Invalid();
          Ref MayFlush = Widens && !Stored.Tagged ? GetMayFlush() : IREmit->Invalid();
          Ref Float = IREmit->_X87ToFloat(StoreSize, Stored.Host, Modes, MayFlush, Stored.HostSize, Stored.Tagged);
          IREmit->_StoreMemFPR(StoreSize, Float, AddrNode, Offset, Align, OffsetType, OffsetScale);
          break;
        }

        StoreStackMem_Helper(CurrentIR, Op, GetStackFormat(Stored));
        break;
      }

      case OP_STORESTACKTOSTACK: { // stores top of stack in another place in stack.
        const auto* Op = IROp->C<IROp_StoreStackToStack>();
        auto Offset = Op->StackLocation;

        auto Value = MigrateToSlowPath_IfInvalid();

        // Need to store st0 to stack location - basically a copy.
        if (SlowPath) {
          StoreStackValueAtOffset_Slow(StackValueAtOffset_Slow(0), Offset);
        } else {
          StackData.setTop(*Value, Offset);
        }
        break;
      }
      case OP_POPSTACKDESTROY: {
        StackPop();
        break;
      }

      case OP_F80STACKXCHANGE: {
        const auto* Op = IROp->C<IROp_F80StackXchange>();
        auto Offset = Op->SrcStack;

        if (Offset == 0) {
          // No-op
          break;
        }

        const auto [ValidTop, StackMemberTop] = StackData.top(0);
        const auto [ValidOffset, StackMemberOffset] = StackData.top(Offset);

        if (ValidTop != StackSlot::VALID || ValidOffset != StackSlot::VALID) {
          // Slow path: do actual memory operations
          StackValue(0);
          StackValue(Offset);
          const auto ValueTop = StackValue(0);
          const auto ValueOffset = StackValue(Offset);
          StoreStackValue(ValueOffset, 0, true);
          StoreStackValue(ValueTop, Offset, true);
        } else {
          // Fast path: swap complete StackMemberInfo preserving Source metadata
          StackData.setTop(StackMemberOffset, 0);
          StackData.setTop(StackMemberTop, Offset);
        }
        break;
      }

      case OP_F80STACKCHANGESIGN:
      case OP_F80STACKABS: {
        const bool Negates = IROp->Op == OP_F80STACKCHANGESIGN;
        auto& Value = StackValue(0);

        if (CanBeHost(Value)) {
          GetHost(Value);
          StackMemberInfo Result {};
          Result.HostSize = Value.HostSize;
          Result.Tagged = Value.Tagged;
          Result.Slots = Value.Slots;
          Result.Host = Negates ? Ref(IREmit->_X87Negate(Value.HostSize, Value.Host)) : Ref(IREmit->_X87Abs(Value.HostSize, Value.Host));
          StoreStackValue(Result);
          break;
        }

        // We need a couple of intermediate instructions to change the sign
        // of a value
        Ref Data = GetStackFormat(Value);
        StackMemberInfo Result {};
        Result.Wide = Value.Wide;
        if (ReducedPrecisionMode) {
          Result.StackDataNode =
            Negates ? Ref(IREmit->_VFNeg(OpSize::i64Bit, OpSize::i64Bit, Data)) : Ref(IREmit->_VFAbs(OpSize::i64Bit, OpSize::i64Bit, Data));
        } else {
          Ref HelperNode = IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, IR::NamedVectorConstant::NAMED_VECTOR_F80_SIGN_MASK);
          Result.StackDataNode =
            Negates ? Ref(IREmit->_VXor(OpSize::i128Bit, Data, HelperNode)) : Ref(IREmit->_VAndn(OpSize::i128Bit, Data, HelperNode));
        }
        StoreStackValue(Result);
        break;
      }

      case OP_F80CMPSTACK: {
        const auto* Op = IROp->C<IROp_F80CmpStack>();
        auto Offset = Op->SrcStack;
        // Loading either can move both to the slow path
        StackValue(0);
        StackValue(Offset);
        Ref CmpNode = Compare(StackValue(0), StackValue(Offset));

        IREmit->ReplaceUsesWithAfter(CodeNode, CmpNode, CodeNode);
        break;
      }
      case OP_F80STACKTEST: {
        const auto* Op = IROp->C<IROp_F80StackTest>();
        auto& Value = StackValue(Op->SrcStack);

        StackMemberInfo Zero {};
        if (CanBeHost(Value)) {
          GetHost(Value);
          Zero = HostResult(ConstantHost(Value.HostSize, 0), Value.HostSize, 0);
        } else {
          Zero.StackDataNode = IREmit->_VCastFromGPR(ReducedPrecisionMode ? OpSize::i64Bit : OpSize::i128Bit, OpSize::i64Bit, GetConstant(0));
        }
        IREmit->ReplaceUsesWithAfter(CodeNode, Compare(Value, Zero), CodeNode);
        break;
      }


      case OP_F80CMPVALUE: {
        const auto* Op = IROp->C<IROp_F80CmpValue>();
        auto Operand = DescribeSource(CurrentIR, CurrentIR.GetNode(Op->X80Src));
        IREmit->ReplaceUsesWithAfter(CodeNode, Compare(StackValue(0), Operand), CodeNode);
        break;
      }

      case OP_SYNCSTACKTOSLOW: {
        // This synchronizes stack values but doesn't necessarily moves us off the FastPath!
        if (!SlowPath) {
          for (size_t i = 0; i < StackData.size; i++) {
            if (StackData.isValid(i)) {
              GetStackFormat(StackData.at(i));
            }
          }
        }
        Ref NewTop = SynchronizeStackValues();
        FlushCachedRegs();
        if (!SlowPath) {
          // The virtual stack goes on; these copies must not keep its slots
          for (auto& Copy : TopValueCache) {
            Copy = StackMemberInfo {Copy.StackDataNode};
          }
        }
        IREmit->ReplaceUsesWithAfter(CodeNode, NewTop, CodeNode);
        break;
      }

      case OP_X87STACKTOP: {
        Ref Top = SlowPath ? GetTopWithCache_Slow() : GetOffsetTopWithCache_Slow(StackData.TopOffset, true);
        IREmit->ReplaceUsesWithAfter(CodeNode, Top, CodeNode);
        break;
      }

      case OP_X87STACKTOINT: {
        const auto* Op = IROp->C<IROp_X87StackToInt>();
        Ref Integer = ToInteger(Op->Header.Size, Op->Truncate);
        IREmit->ReplaceUsesWithAfter(CodeNode, Integer, CodeNode);
        break;
      }

      case OP_STACKFORCESLOW: {
        MigrateToSlowPathIf(true);
        InvalidateCachedRegs();
        break;
      }

      case OP_INCSTACKTOP: {
        if (SlowPath) {
          UpdateTopForPop_Slow(false);
        } else {
          StackData.rotate(false);
        }
        break;
      }

      case OP_DECSTACKTOP: {
        if (SlowPath) {
          UpdateTopForPush_Slow();
        } else {
          StackData.rotate(true);
        }
        break;
      }

      case OP_F80ROUNDSTACK: {
        auto& Value = StackValue(0);
        if (ReducedPrecisionMode) {
          StoreStackValue(StackMemberInfo {IREmit->_Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, GetStackFormat(Value), RoundMode::Host)});
        } else if (CanBeHost(Value)) {
          GetHost(Value);
          const auto Slot = AllocateSlot(Value.Slots);
          StoreStackValue(HostResult(IREmit->_X87Round(Value.HostSize, Value.Host, Value.Tagged, Slot), Value.HostSize, 1U << Slot));
        } else {
          StoreStackValue(StackMemberInfo {IREmit->_F80Round(GetStackFormat(Value))});
        }
        break;
      }

      case OP_F80VBSLSTACK: {
        const auto* Op = IROp->C<IROp_F80VBSLStack>();

        auto StackOffset1 = Op->SrcStack1;
        auto StackOffset2 = Op->SrcStack2;
        Ref Mask = CurrentIR.GetNode(Op->VectorMask);
        // Either can move both to the slow path
        StackValue(StackOffset1);
        StackValue(StackOffset2);
        auto& Value1 = StackValue(StackOffset1);
        auto& Value2 = StackValue(StackOffset2);

        StackMemberInfo Result {};
        // A result that could name many slots would run out of them
        constexpr int MaxSlots = 2;
        if (Value1.Host && Value2.Host && Value1.HostSize == Value2.HostSize && Value1.Tagged == Value2.Tagged &&
            std::popcount<uint16_t>(Value1.Slots | Value2.Slots) <= MaxSlots) {
          Result = Value1;
          Result.StackDataNode = nullptr;
          Result.Integer = nullptr;
          Result.Source.reset();
          Result.Host = IREmit->_VBSL(OpSize::i128Bit, Mask, Value1.Host, Value2.Host);
          Result.Slots = Value1.Slots | Value2.Slots;
        } else {
          Ref Data1 = GetStackFormat(Value1);
          Ref Data2 = GetStackFormat(Value2);
          Result.StackDataNode = IREmit->_VBSL(OpSize::i128Bit, Mask, Data1, Data2);
          Result.Wide = Value1.Wide || Value2.Wide;
        }
        StoreStackValue(Result, 0, StackOffset1 && StackOffset2);
        break;
      }

      default: LOGMAN_THROW_A_FMT(false, "IROp was expected to be lowered");
      }
      IREmit->Remove(CodeNode);
    }

    auto Last = CurrentIR.at(BlockIROp->Last);
    --Last;
    auto [LastCodeNode, LastIROp] = Last();
    LOGMAN_THROW_A_FMT(IsBlockExit(LastIROp->Op), "must be exit");
    IREmit->SetWriteCursorBefore(LastCodeNode);
    SynchronizeStackValues();
    FlushCachedRegs();
  }
}

fextl::unique_ptr<Pass> CreateX87StackOptimizationPass(const HostFeatures& Features, OpSize GPROpSize) {
  return fextl::make_unique<X87StackOptimization>(Features, GPROpSize);
}
} // namespace FEXCore::IR
