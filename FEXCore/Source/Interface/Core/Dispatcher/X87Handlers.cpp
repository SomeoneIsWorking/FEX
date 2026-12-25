// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
desc: x87 operations on host floats that a host operation alone does not answer
$end_info$
*/

#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/X87Values.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>

#include <array>

// The JIT calls these with operands in VTMP1 and VTMP2 and an X87::Descriptor in TMP2, and takes the result from
// VTMP1 or TMP1. They touch no other register, nor NZCV.

namespace FEXCore::CPU {
namespace {
  constexpr auto X = ARMEmitter::Size::i64Bit;
  constexpr auto W = ARMEmitter::Size::i32Bit;
  constexpr auto SP = ARMEmitter::Reg::rsp;
  using D = X87::Descriptor;

  constexpr uint32_t F80_SIGN_BIT = 15;

  // Stack frame
  constexpr uint32_t FRAME_SIZE = 48;
  constexpr uint32_t FRAME_A = 0;
  constexpr uint32_t FRAME_B = 16;
  constexpr uint32_t FRAME_DESCRIPTOR = 32;

  constexpr uint32_t X87_SLOTS = offsetof(FEXCore::Core::CpuStateFrame, X87Slots);
} // namespace

void Dispatcher::EnterX87Handler() {
  stp<ARMEmitter::IndexType::PRE>(VTMP1.Q(), VTMP2.Q(), SP, -int32_t(FRAME_SIZE));
  stp<ARMEmitter::IndexType::OFFSET>(TMP2, ARMEmitter::XReg::lr, SP, FRAME_DESCRIPTOR);
}

void Dispatcher::LeaveX87Handler() {
  ldp<ARMEmitter::IndexType::OFFSET>(TMP2, ARMEmitter::XReg::lr, SP, FRAME_DESCRIPTOR);
  add(X, SP, SP, FRAME_SIZE);
  ret();
}

// The 80-bit value in VTMP1 of the host float in VTMP1. Which kind it is, is in TMP1: bits D::IS_64 and D::TAGGED.
void Dispatcher::EmitX87Box(X87Routines& Routines) {
  (void)Bind(&Routines.Box);
  const auto Fraction = TMP3, Exponent = TMP2, Sign = TMP4;

  ARMEmitter::ForwardLabel Expand64;
  const auto Expand = [&](bool Is64) {
    ARMEmitter::ForwardLabel ZeroOrDenormal, InfOrNaN, NaN, Zero, Pack;
    const uint32_t Bias = Is64 ? 0x3C00 : 0x3F80;
    const uint32_t ExponentBits = Is64 ? 11 : 8;
    const uint32_t FractionBits = Is64 ? 52 : 23;

    if (Is64) {
      fmov(X, Fraction, VTMP1.D());
    } else {
      fmov(W, Fraction, VTMP1.S());
    }
    ubfx(X, Exponent, Fraction, FractionBits, ExponentBits);
    lsr(X, Sign, Fraction, FractionBits + ExponentBits);
    // The fraction goes to the top
    lsl(X, Fraction, Fraction, 64 - FractionBits);
    (void)cbz(W, Exponent, &ZeroOrDenormal);
    add(W, Exponent, Exponent, 1);
    (void)tbnz(Exponent, ExponentBits, &InfOrNaN);
    add(W, Exponent, Exponent, (Bias & ~0xFFFU));
    add(W, Exponent, Exponent, (Bias & 0xFFFU) - 1);
    lsr(X, Fraction, Fraction, 1);
    orr(X, Fraction, Fraction, 1ULL << 63);
    (void)b(&Pack);

    (void)Bind(&ZeroOrDenormal);
    (void)cbz(X, Fraction, &Pack);
    clz(X, TMP1, Fraction);
    lslv(X, Fraction, Fraction, TMP1);
    LoadConstant(X, Exponent, Bias);
    sub(X, Exponent, Exponent, TMP1);
    (void)b(&Pack);

    (void)Bind(&InfOrNaN);
    LoadConstant(X, Exponent, 0x7FFF);
    (void)cbnz(X, Fraction, &NaN);
    orr(X, Fraction, Fraction, 1ULL << 63);
    (void)b(&Pack);

    // A tag names its slot; any other NaN becomes a quiet one
    (void)Bind(&NaN);
    ARMEmitter::ForwardLabel Tagged;
    (void)tbnz(TMP1, D::TAGGED, &Tagged);
    lsr(X, Fraction, Fraction, 1);
    orr(X, Fraction, Fraction, 0b11ULL << 62);
    (void)b(&Pack);

    (void)Bind(&Tagged);
    lsr(X, Fraction, Fraction, 64 - FractionBits);
    if (!Is64) {
      ARMEmitter::ForwardLabel Whole;
      (void)tbz(Fraction, X87::TAG_DOUBLE_BIT, &Whole);
      LoadX87SlotDouble(VTMP1, Fraction, Sign);
      (void)b(&Expand64);
      (void)Bind(&Whole);
    }
    and_(X, Fraction, Fraction, (1U << D::SLOT_BITS) - 1);
    add(X, TMP1, STATE.R(), Fraction, ARMEmitter::ShiftType::LSL, 4);
    ldr(VTMP1.Q(), TMP1, X87_SLOTS);
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP1, VTMP1, 4);
    orr(W, TMP1, TMP1, Sign, ARMEmitter::ShiftType::LSL, F80_SIGN_BIT);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, TMP1);
    ret();

    (void)Bind(&Pack);
    orr(W, Exponent, Exponent, Sign, ARMEmitter::ShiftType::LSL, F80_SIGN_BIT);
    fmov(X, VTMP1.D(), Fraction);
    ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Exponent);
    ret();
  };

  (void)tbnz(TMP1, D::IS_64, &Expand64);
  Expand(false);
  (void)Bind(&Expand64);
  Expand(true);
}

// The tagged host float in VTMP1 of the 80-bit value in VTMP1, by the descriptor in TMP2. The second entry puts any
// value in the slot in 80 bits.
void Dispatcher::EmitX87Unbox(X87Routines& Routines) {
  (void)Bind(&Routines.Unbox);
  ARMEmitter::ForwardLabel ToTag, NoSignificand, Infinity, Special;
  const auto Significand = TMP1, Exponent = TMP3, Sign = TMP4;
  // Special: an exponent and no fraction
  const auto Insert = [&](bool To64, bool WithFraction) {
    const uint32_t FractionBits = To64 ? 52 : 23;
    const uint32_t ExponentBits = To64 ? 11 : 8;
    if (WithFraction) {
      fmov(X, Significand, VTMP1.D());
      ubfx(X, Significand, Significand, 63 - FractionBits, FractionBits);
    } else {
      LoadConstant(X, Significand, 0);
    }
    bfi(X, Significand, Exponent, FractionBits, ExponentBits);
    bfi(X, Significand, Sign, FractionBits + ExponentBits, 1);
    if (To64) {
      fmov(X, VTMP1.D(), Significand);
    } else {
      fmov(W, VTMP1.S(), Significand);
    }
    ret();
  };

  fmov(X, Significand, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(Exponent, VTMP1, 4);
  lsr(W, Sign, Exponent, F80_SIGN_BIT);
  and_(W, Exponent, Exponent, 0x7FFF);
  (void)cbz(X, Significand, &NoSignificand);
  (void)tbz(Significand, 63, &ToTag);
  (void)cbz(W, Exponent, &ToTag);
  add(W, Exponent, Exponent, 1);
  (void)tbnz(Exponent, F80_SIGN_BIT, &Infinity);

  // Leaves the exponent for the host's format
  const auto Fit = [&](bool To64, ARMEmitter::ForwardLabel* Not) {
    const uint32_t Bias = To64 ? 0x3C00 : 0x3F80;
    lsl(X, Significand, Significand, To64 ? 64 - 11 : 64 - 40);
    (void)cbnz(X, Significand, Not);
    // One more than the host's exponent, which has to be at least two
    sub(W, Exponent, Exponent, (Bias >> 12), true);
    sub(W, Exponent, Exponent, (Bias & 0xFFF));
    sub(W, Significand, Exponent, 2);
    (void)tbnz(Significand, 31, Not);
    lsr(W, Significand, Exponent, To64 ? 11 : 8);
    (void)cbnz(W, Significand, Not);
    sub(W, Exponent, Exponent, 1);
  };
  ARMEmitter::ForwardLabel Fit64, NotFloat;
  (void)tbnz(TMP2, D::RESULT_64, &Fit64);
  Fit(false, &NotFloat);
  Insert(false, true);
  (void)Bind(&Fit64);
  Fit(true, &ToTag);
  Insert(true, true);

  (void)Bind(&NotFloat);
  fmov(X, Significand, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(Exponent, VTMP1, 4);
  and_(W, Exponent, Exponent, 0x7FFF);
  add(W, Exponent, Exponent, 1);
  Fit(true, &ToTag);
  fmov(X, Significand, VTMP1.D());
  ubfx(X, Significand, Significand, 11, 52);
  bfi(X, Significand, Exponent, 52, 11);
  StoreX87SlotDouble(Significand, Sign, Exponent);
  ret();

  (void)Bind(&NoSignificand);
  (void)cbnz(W, Exponent, &ToTag);
  (void)b(&Special);
  (void)Bind(&Infinity);
  lsl(X, Significand, Significand, 1);
  (void)cbnz(X, Significand, &ToTag);
  LoadConstant(X, Exponent, 0x7FF);
  (void)Bind(&Special);
  ARMEmitter::ForwardLabel Special64;
  (void)tbnz(TMP2, D::RESULT_64, &Special64);
  Insert(false, false);
  (void)Bind(&Special64);
  Insert(true, false);

  (void)Bind(&ToTag);
  (void)Bind(&Routines.Tag);
  umov<ARMEmitter::SubRegSize::i16Bit>(Exponent, VTMP1, 4);
  lsr(W, Sign, Exponent, F80_SIGN_BIT);
  and_(W, Exponent, Exponent, 0x7FFF);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Exponent);
  and_(W, Exponent, TMP2, (1U << D::SLOT_BITS) - 1);
  add(X, TMP1, STATE.R(), Exponent, ARMEmitter::ShiftType::LSL, 4);
  str(VTMP1.Q(), TMP1, X87_SLOTS);
  ARMEmitter::ForwardLabel Tag64;
  (void)tbnz(TMP2, D::RESULT_64, &Tag64);
  orr(W, Exponent, Exponent, 0x7FC0'0000);
  orr(W, Exponent, Exponent, Sign, ARMEmitter::ShiftType::LSL, 31);
  fmov(W, VTMP1.S(), Exponent);
  ret();
  (void)Bind(&Tag64);
  orr(X, Exponent, Exponent, 0x7FF8'0000'0000'0000);
  orr(X, Exponent, Exponent, Sign, ARMEmitter::ShiftType::LSL, 63);
  fmov(X, VTMP1.D(), Exponent);
  ret();
}

// VTMP1 to its 80-bit value, by the operand kind at DescriptorBit. The descriptor comes from the frame.
void Dispatcher::BoxX87Operand(X87Routines& Routines, uint32_t DescriptorBit) {
  ldr(TMP1, SP, FRAME_DESCRIPTOR);
  ubfx(W, TMP1, TMP1, DescriptorBit, D::OPERAND_BITS);
  (void)bl(&Routines.Box);
}

void Dispatcher::CallF80Handler(FEXCore::Core::FallbackHandlerIndex Softfloat) {
  ldr(TMP1, FALLBACK_HANDLER_OFFSET(Softfloat, ABIHandler));
  ldr(TMP4, FALLBACK_HANDLER_OFFSET(Softfloat, Func));
  blr(TMP1);
}

// The double in the slot that the tag in Bits names, with the sign in Sign, which it leaves alone. Bits gets its bits.
void Dispatcher::LoadX87SlotDouble(ARMEmitter::VRegister Value, ARMEmitter::Register Bits, ARMEmitter::Register Sign) {
  and_(X, Bits, Bits, (1U << D::SLOT_BITS) - 1);
  add(X, Bits, STATE.R(), Bits, ARMEmitter::ShiftType::LSL, 4);
  ldr(Bits.X(), Bits, X87_SLOTS);
  orr(X, Bits, Bits, Sign, ARMEmitter::ShiftType::LSL, 63);
  fmov(X, Value.D(), Bits);
}

// Puts a double without its sign in the slot of the descriptor in TMP2, and the float that is its tag in VTMP1
void Dispatcher::StoreX87SlotDouble(ARMEmitter::Register Bits, ARMEmitter::Register Sign, ARMEmitter::Register Scratch) {
  and_(X, Scratch, TMP2, (1U << D::SLOT_BITS) - 1);
  orr(W, Sign, Scratch, Sign, ARMEmitter::ShiftType::LSL, 31);
  orr(W, Sign, Sign, 0x7FC0'0000);
  orr(W, Sign, Sign, 1U << X87::TAG_DOUBLE_BIT);
  add(X, Scratch, STATE.R(), Scratch, ARMEmitter::ShiftType::LSL, 4);
  str(Bits.X(), Scratch, X87_SLOTS);
  fmov(W, VTMP1.S(), Sign);
}

// Widens in place and leaves the double's bits in Bits; infinities, denormals, NaNs and tags go to Slow, but for tags of a
// double. Value stays what it was then. Clobbers TMP1.
void Dispatcher::X87OperandToDouble(ARMEmitter::VRegister Value, ARMEmitter::Register Bits, uint32_t DescriptorBit, ARMEmitter::ForwardLabel* Slow) {
  ARMEmitter::ForwardLabel Is64, Zero32, Special32, Zero64, Done;
  (void)tbnz(TMP2, DescriptorBit + D::IS_64, &Is64);
  fmov(W, Bits, Value.S());
  ubfx(W, TMP1, Bits, 23, 8);
  (void)cbz(W, TMP1, &Zero32);
  add(W, TMP1, TMP1, 1);
  (void)tbnz(TMP1, 8, &Special32);
  fcvt(Value.D(), Value.S());
  fmov(X, Bits, Value.D());
  (void)b(&Done);
  (void)Bind(&Zero32);
  lsl(W, TMP1, Bits, 1);
  (void)cbnz(W, TMP1, Slow);
  fcvt(Value.D(), Value.S());
  fmov(X, Bits, Value.D());
  (void)b(&Done);
  (void)Bind(&Special32);
  (void)tbz(TMP2, DescriptorBit + D::TAGGED, Slow);
  (void)tbz(Bits, X87::TAG_DOUBLE_BIT, Slow);
  lsr(W, TMP1, Bits, 31);
  LoadX87SlotDouble(Value, Bits, TMP1);
  (void)b(&Done);

  (void)Bind(&Is64);
  fmov(X, Bits, Value.D());
  ubfx(X, TMP1, Bits, 52, 11);
  (void)cbz(W, TMP1, &Zero64);
  add(W, TMP1, TMP1, 1);
  (void)tbnz(TMP1, 11, Slow);
  (void)b(&Done);
  (void)Bind(&Zero64);
  lsl(X, TMP1, Bits, 1);
  (void)cbnz(X, TMP1, Slow);
  (void)Bind(&Done);
}

// Goes to Outside when a float's exponent does not pass X87::EXPONENT_MASK. Clobbers TMP1.
void Dispatcher::CheckX87FloatExponent(ARMEmitter::VRegister Value, ARMEmitter::ForwardLabel* Outside) {
  fmov(W, TMP1, Value.S());
  lsr(W, TMP1, TMP1, 20);
  add(W, TMP1, TMP1, 1 << 3);
  and_(W, TMP1, TMP1, X87::EXPONENT_MASK);
  (void)cbz(W, TMP1, Outside);
}

uint64_t Dispatcher::EmitX87Arith(X87Routines& Routines, FEXCore::Core::X87HandlerIndex Handler, FEXCore::Core::FallbackHandlerIndex Softfloat) {
  const auto Address = GetCursorAddress<uint64_t>();
  const bool Unary = Handler == Core::X87HANDLER_SQRT;
  ARMEmitter::ForwardLabel Slow, NotZero, FloatResult, FloatPrecision, NoTie, Exact, Done, TagDouble;
  EnterX87Handler();

  // In doubles again, by the modes there are now: exact zeros, and precisions the block was not made for
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(W, TMP1, TMP1, 8, 4); // rounding control above precision control
  and_(W, TMP1, TMP1, ~2U);
  (void)cbnz(W, TMP1, &Slow);
  mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
  ubfx(W, TMP1, TMP1, 22, 2);
  (void)cbnz(W, TMP1, &Slow);

  const auto BitsA = TMP3, BitsB = TMP4;
  X87OperandToDouble(VTMP1, BitsA, D::A, &Slow);
  if (!Unary) {
    X87OperandToDouble(VTMP2, BitsB, D::B, &Slow);
  }
  switch (Handler) {
  case Core::X87HANDLER_ADD: fadd(VTMP1.D(), VTMP1.D(), VTMP2.D()); break;
  case Core::X87HANDLER_SUB: fsub(VTMP1.D(), VTMP1.D(), VTMP2.D()); break;
  case Core::X87HANDLER_MUL: fmul(VTMP1.D(), VTMP1.D(), VTMP2.D()); break;
  case Core::X87HANDLER_DIV: fdiv(VTMP1.D(), VTMP1.D(), VTMP2.D()); break;
  case Core::X87HANDLER_SQRT: fsqrt(VTMP1.D(), VTMP1.D()); break;
  default: ERROR_AND_DIE_FMT("Not an arithmetic x87 handler: {}", ToUnderlying(Handler));
  }
  fmov(X, TMP1, VTMP1.D());
  lsl(X, TMP1, TMP1, 1);
  (void)cbnz(X, TMP1, &NotZero);

  // A zero that is exact, not a flushed or rounded result
  lsl(X, BitsA, BitsA, 1);
  if (Handler == Core::X87HANDLER_ADD || Handler == Core::X87HANDLER_SUB) {
    lsl(X, BitsB, BitsB, 1);
    eor(X, BitsA, BitsA, BitsB);
  } else if (Handler == Core::X87HANDLER_MUL) {
    (void)cbz(X, BitsA, &Exact);
    lsl(X, BitsA, BitsB, 1);
  }
  (void)cbnz(X, BitsA, &Slow);
  (void)Bind(&Exact);
  (void)tbz(TMP2, D::RESULT_64, &FloatResult);
  (void)b(&Done);

  (void)Bind(&NotZero);
  fmov(X, TMP1, VTMP1.D());
  lsr(X, TMP1, TMP1, 52);
  add(W, TMP1, TMP1, 1);
  and_(W, TMP1, TMP1, X87::EXPONENT_MASK);
  (void)cbz(W, TMP1, &Slow);
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  (void)tbz(TMP1, 9, &FloatPrecision);

  // 53 bits; when a float is wanted and this is none, a tag of the double
  (void)tbnz(TMP2, D::RESULT_64, &Done);
  fmov(X, BitsA, VTMP1.D());
  lsl(X, TMP1, BitsA, 64 - 29);
  (void)cbnz(X, TMP1, &TagDouble);
  fcvt(VTMP2.S(), VTMP1.D());
  CheckX87FloatExponent(VTMP2, &TagDouble);
  (void)b(&FloatResult);

  (void)Bind(&TagDouble);
  lsr(X, BitsB, BitsA, 63);
  and_(X, BitsA, BitsA, ~(1ULL << 63));
  StoreX87SlotDouble(BitsA, BitsB, TMP1);
  (void)b(&Done);

  // 24 bits; the double is half way between two floats, and says so only when it is exact
  (void)Bind(&FloatPrecision);
  fmov(X, TMP1, VTMP1.D());
  and_(X, TMP1, TMP1, 0x1FFF'FFFF);
  eor(X, TMP1, TMP1, 0x1000'0000);
  (void)cbnz(X, TMP1, &NoTie);
  if (Handler == Core::X87HANDLER_MUL) {
    // The error of the product
    fmov(X, VTMP2.D(), BitsA);
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::QReg::q2, SP, -16);
    fmov(X, ARMEmitter::DReg::d2, BitsB);
    fmsub(VTMP2.D(), VTMP2.D(), ARMEmitter::DReg::d2, VTMP1.D());
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::QReg::q2, SP, 16);
    fmov(X, TMP1, VTMP2.D());
    lsl(X, TMP1, TMP1, 1);
    (void)cbnz(X, TMP1, &Slow);
  } else if (Handler == Core::X87HANDLER_ADD || Handler == Core::X87HANDLER_SUB) {
    // Each operand is the sum less the other only when nothing was lost
    if (Handler == Core::X87HANDLER_ADD) {
      fsub(VTMP2.D(), VTMP1.D(), VTMP2.D());
    } else {
      fadd(VTMP2.D(), VTMP1.D(), VTMP2.D());
    }
    fmov(X, TMP1, VTMP2.D());
    eor(X, TMP1, TMP1, BitsA);
    (void)cbnz(X, TMP1, &Slow);
    fmov(X, VTMP2.D(), BitsA);
    if (Handler == Core::X87HANDLER_ADD) {
      fsub(VTMP2.D(), VTMP1.D(), VTMP2.D());
    } else {
      fsub(VTMP2.D(), VTMP2.D(), VTMP1.D());
    }
    fmov(X, TMP1, VTMP2.D());
    eor(X, TMP1, TMP1, BitsB);
    (void)cbnz(X, TMP1, &Slow);
  } else {
    (void)b(&Slow);
  }
  (void)Bind(&NoTie);
  fcvt(VTMP1.S(), VTMP1.D());
  CheckX87FloatExponent(VTMP1, &Slow);
  ARMEmitter::ForwardLabel Finished;
  (void)tbz(TMP2, D::RESULT_64, &Finished);
  fcvt(VTMP1.D(), VTMP1.S());
  (void)b(&Finished);

  (void)Bind(&FloatResult);
  fcvt(VTMP1.S(), VTMP1.D());
  (void)Bind(&Finished);
  (void)Bind(&Done);
  LeaveX87Handler();

  (void)Bind(&Slow);
  if (Unary) {
    ldr(VTMP1.Q(), SP, FRAME_A);
    BoxX87Operand(Routines, D::A);
  } else {
    ldr(VTMP1.Q(), SP, FRAME_A);
    BoxX87Operand(Routines, D::A);
    str(VTMP1.Q(), SP, FRAME_A);
    ldr(VTMP1.Q(), SP, FRAME_B);
    BoxX87Operand(Routines, D::B);
    mov(VTMP2.Q(), VTMP1.Q());
    ldr(VTMP1.Q(), SP, FRAME_A);
  }
  CallF80Handler(Softfloat);
  ldr(TMP2, SP, FRAME_DESCRIPTOR);
  (void)bl(&Routines.Unbox);
  LeaveX87Handler();
  return Address;
}

uint64_t Dispatcher::EmitX87Convert(X87Routines& Routines, FEXCore::Core::FallbackHandlerIndex Softfloat, uint32_t FloatBits, bool ToInt16) {
  const auto Address = GetCursorAddress<uint64_t>();
  if (FloatBits) {
    // A zero, or a double in a block made for another precision
    ARMEmitter::ForwardLabel Slow, Zero;
    X87OperandToDouble(VTMP1, TMP3, D::A, &Slow);
    if (FloatBits == 32) {
      orr(W, TMP2, TMP2, 1U << (D::A + D::IS_64)); // what the slow path finds now
      lsl(X, TMP1, TMP3, 1);
      (void)cbz(X, TMP1, &Zero);
      ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
      ubfx(W, TMP1, TMP1, 10, 2);
      mrs(TMP4, ARMEmitter::SystemRegister::FPCR);
      ubfx(W, TMP4, TMP4, 22, 2);
      orr(W, TMP1, TMP1, TMP4);
      (void)cbnz(W, TMP1, &Slow);
      fcvt(VTMP2.S(), VTMP1.D());
      CheckX87FloatExponent(VTMP2, &Slow);
      (void)Bind(&Zero);
      fcvt(VTMP1.S(), VTMP1.D());
    }
    ret();
    (void)Bind(&Slow);
  }
  EnterX87Handler();
  BoxX87Operand(Routines, D::A);
  if (ToInt16) {
    // softfloat converts to 32 bits, so what does not fit in 16 is found here
    constexpr size_t InvalidFlag = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_IE_LOC;
    umov<ARMEmitter::SubRegSize::i16Bit>(TMP1, VTMP1, 4);
    and_(W, TMP1, TMP1, 0x7FFF);
    LoadConstant(W, TMP2, 0x400D);
    sub(W, TMP1, TMP2, TMP1);
    ldrb(TMP2, STATE, InvalidFlag);
    orr(W, TMP2, TMP2, TMP1, ARMEmitter::ShiftType::LSR, 31);
    strb(TMP2, STATE, InvalidFlag);
  }
  CallF80Handler(Softfloat);
  LeaveX87Handler();
  return Address;
}

uint64_t Dispatcher::EmitX87Compare(X87Routines& Routines) {
  const auto Address = GetCursorAddress<uint64_t>();
  ARMEmitter::ForwardLabel Slow;
  EnterX87Handler();
  X87OperandToDouble(VTMP1, TMP3, D::A, &Slow);
  X87OperandToDouble(VTMP2, TMP4, D::B, &Slow);
  fcmge(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1, VTMP2);
  fmov(X, TMP1, VTMP1.D());
  fmov(X, VTMP1.D(), TMP3);
  fcmge(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP2, VTMP1);
  fmov(X, TMP3, VTMP1.D());
  // Both: equal. Only the second: less.
  static_assert(IR::FCMP_FLAG_EQ == 0 && IR::FCMP_FLAG_LT == 1);
  add(W, TMP1, TMP1, 2);
  and_(W, TMP1, TMP1, TMP3);
  LeaveX87Handler();

  (void)Bind(&Slow);
  ldr(VTMP1.Q(), SP, FRAME_A);
  BoxX87Operand(Routines, D::A);
  str(VTMP1.Q(), SP, FRAME_A);
  ldr(VTMP1.Q(), SP, FRAME_B);
  BoxX87Operand(Routines, D::B);
  mov(VTMP2.Q(), VTMP1.Q());
  ldr(VTMP1.Q(), SP, FRAME_A);
  CallF80Handler(Core::OPINDEX_F80CMP);
  LeaveX87Handler();
  return Address;
}

uint64_t Dispatcher::EmitX87Round(X87Routines& Routines) {
  const auto Address = GetCursorAddress<uint64_t>();
  EnterX87Handler();
  BoxX87Operand(Routines, D::A);
  CallF80Handler(Core::OPINDEX_F80ROUND);
  ldr(TMP2, SP, FRAME_DESCRIPTOR);
  (void)bl(&Routines.Unbox);
  LeaveX87Handler();
  return Address;
}

// The integer in TMP3, of more than 53 bits, in its slot
uint64_t Dispatcher::EmitX87FromInt64(X87Routines& Routines) {
  const auto Address = GetCursorAddress<uint64_t>();
  const auto Sign = TMP1, Magnitude = TMP3, Zeros = TMP4;
  asr(X, Sign, TMP3, 63);
  eor(X, Magnitude, TMP3, Sign);
  sub(X, Magnitude, Magnitude, Sign);
  clz(X, Zeros, Magnitude);
  lslv(X, Magnitude, Magnitude, Zeros);
  fmov(X, VTMP1.D(), Magnitude);
  LoadConstant(X, Magnitude, 0x3FFF + 63);
  sub(X, Magnitude, Magnitude, Zeros);
  bfi(X, Magnitude, Sign, F80_SIGN_BIT, 1);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Magnitude);
  (void)b(&Routines.Tag);
  return Address;
}

void Dispatcher::EmitX87Handlers() {
  X87Routines Routines;
  EmitX87Box(Routines);
  EmitX87Unbox(Routines);

  auto& Handlers = X87HandlerAddresses;
  Handlers[Core::X87HANDLER_ADD] = EmitX87Arith(Routines, Core::X87HANDLER_ADD, Core::OPINDEX_F80ADD);
  Handlers[Core::X87HANDLER_SUB] = EmitX87Arith(Routines, Core::X87HANDLER_SUB, Core::OPINDEX_F80SUB);
  Handlers[Core::X87HANDLER_MUL] = EmitX87Arith(Routines, Core::X87HANDLER_MUL, Core::OPINDEX_F80MUL);
  Handlers[Core::X87HANDLER_DIV] = EmitX87Arith(Routines, Core::X87HANDLER_DIV, Core::OPINDEX_F80DIV);
  Handlers[Core::X87HANDLER_SQRT] = EmitX87Arith(Routines, Core::X87HANDLER_SQRT, Core::OPINDEX_F80SQRT);
  Handlers[Core::X87HANDLER_ROUND] = EmitX87Round(Routines);
  Handlers[Core::X87HANDLER_COMPARE] = EmitX87Compare(Routines);
  Handlers[Core::X87HANDLER_TO_F32] = EmitX87Convert(Routines, Core::OPINDEX_F80CVT_4, 32, false);
  Handlers[Core::X87HANDLER_TO_F64] = EmitX87Convert(Routines, Core::OPINDEX_F80CVT_8, 64, false);
  Handlers[Core::X87HANDLER_TO_I16] = EmitX87Convert(Routines, Core::OPINDEX_F80CVTINT_2, 0, true);
  Handlers[Core::X87HANDLER_TO_I32] = EmitX87Convert(Routines, Core::OPINDEX_F80CVTINT_4, 0, false);
  Handlers[Core::X87HANDLER_TO_I64] = EmitX87Convert(Routines, Core::OPINDEX_F80CVTINT_8, 0, false);
  Handlers[Core::X87HANDLER_TRUNCATE_TO_I16] = EmitX87Convert(Routines, Core::OPINDEX_F80CVTINT_TRUNC2, 0, true);
  Handlers[Core::X87HANDLER_TRUNCATE_TO_I32] = EmitX87Convert(Routines, Core::OPINDEX_F80CVTINT_TRUNC4, 0, false);
  Handlers[Core::X87HANDLER_TRUNCATE_TO_I64] = EmitX87Convert(Routines, Core::OPINDEX_F80CVTINT_TRUNC8, 0, false);

  Handlers[Core::X87HANDLER_BOX] = GetCursorAddress<uint64_t>();
  ubfx(W, TMP1, TMP2, D::A, D::OPERAND_BITS);
  (void)b(&Routines.Box);
  Handlers[Core::X87HANDLER_UNBOX] = GetCursorAddress<uint64_t>();
  (void)b(&Routines.Unbox);
  Handlers[Core::X87HANDLER_FROM_I64] = EmitX87FromInt64(Routines);
}
} // namespace FEXCore::CPU
