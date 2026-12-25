// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
desc: x87 operations on values held as host floats
$end_info$
*/

#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/X87Values.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>

// None of this touches NZCV, which holds the guest's flags.

namespace FEXCore::CPU {
namespace {
  constexpr auto X = ARMEmitter::Size::i64Bit;
  constexpr auto W = ARMEmitter::Size::i32Bit;

  constexpr ARMEmitter::ScalarRegSize ScalarSize(bool Is64) {
    return Is64 ? ARMEmitter::ScalarRegSize::i64Bit : ARMEmitter::ScalarRegSize::i32Bit;
  }
} // namespace

// Binds the place the handler comes back to, which is here
void Arm64JITCore::ReturnFromX87Handler(X87HandlerCall&& Call) {
  BindOrRestart(&Call.Return);
  PendingX87HandlerCalls.emplace_back(std::move(Call));
}

void Arm64JITCore::EmitX87HandlerCalls() {
  for (auto& Call : PendingX87HandlerCalls) {
    BindOrRestart(&Call.Entry);
    // Either operand may be a copy in VTMP1
    if (Call.B && *Call.B != VTMP2) {
      mov(VTMP2.Q(), Call.B->Q());
    }
    if (Call.A && *Call.A != VTMP1) {
      mov(VTMP1.Q(), Call.A->Q());
    }
    if (Call.Integer) {
      mov(X, TMP3, *Call.Integer);
    }
    str<ARMEmitter::IndexType::PRE>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, -16);
    movz(W, TMP2, Call.Descriptor);
    ldr(TMP1, STATE_PTR_IDX(CpuStateFrame, Pointers.X87Handlers, Call.Handler));
    blr(TMP1);
    ldr<ARMEmitter::IndexType::POST>(ARMEmitter::XReg::lr, ARMEmitter::Reg::rsp, 16);
    if (const auto* Vector = std::get_if<ARMEmitter::VRegister>(&Call.Result)) {
      mov(Vector->Q(), VTMP1.Q());
    } else {
      mov(X, std::get<ARMEmitter::Register>(Call.Result), TMP1);
    }
    b_OrRestart(&Call.Return);
  }
  PendingX87HandlerCalls.clear();
}

void Arm64JITCore::CheckX87Exponent(ARMEmitter::VRegister Value, bool Is64, ARMEmitter::Register Modes, ARMEmitter::ForwardLabel* Slow) {
  if (Is64) {
    fmov(X, TMP1, Value.D());
    lsr(X, TMP1, TMP1, 52);
    add(W, TMP1, TMP1, 1);
  } else {
    fmov(W, TMP1, Value.S());
    lsr(W, TMP1, TMP1, 20);
    add(W, TMP1, TMP1, 1 << 3);
  }
  // Modes is X87::EXPONENT_MASK or nothing; the float's exponent sits three bits higher
  and_(W, TMP1, TMP1, Modes);
  cbz_OrRestart(W, TMP1, Slow);
}

void Arm64JITCore::CheckX87NotNaN(ARMEmitter::VRegister Value, bool Is64, ARMEmitter::ForwardLabel* Slow) {
  fcmeq(ScalarSize(Is64), VTMP1, Value, Value);
  fmov(W, TMP1, VTMP1.S());
  cbz_OrRestart(W, TMP1, Slow);
}

// With FPCR.NEP the scalar conversions merge into the destination, which would make them wait for its last value
void Arm64JITCore::X87FloatToDouble(ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src) {
  if (HostSupportsAFP) {
    fcvtl(ARMEmitter::SubRegSize::i64Bit, Dst, Src);
  } else {
    fcvt(Dst.D(), Src.S());
  }
}

void Arm64JITCore::X87DoubleToFloat(ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src) {
  if (HostSupportsAFP) {
    fcvtn(ARMEmitter::SubRegSize::i32Bit, Dst, Src);
  } else {
    fcvt(Dst.S(), Src.D());
  }
}

void Arm64JITCore::BoxX87(ARMEmitter::VRegister Dst, ARMEmitter::Register Significand, ARMEmitter::Register SignExponent) {
  fmov(X, Dst.D(), Significand);
  ins(ARMEmitter::SubRegSize::i16Bit, Dst, 4, SignExponent);
}

DEF_OP(X87Modes) {
  const auto Op = IROp->C<IR::IROp_X87Modes>();
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  if (Op->Precision == 0xFF) {
    ubfx(W, TMP1, TMP1, 10, 2);
  } else {
    ubfx(W, TMP1, TMP1, 8, 4); // rounding control above precision control
    if (Op->Precision) {
      eor(W, TMP1, TMP1, Op->Precision);
    }
  }
  mrs(TMP2, ARMEmitter::SystemRegister::FPCR);
  ubfx(W, TMP2, TMP2, 22, 2);
  orr(W, TMP1, TMP1, TMP2);
  sub(W, TMP1, TMP1, 1);
  and_(W, GetReg(Node), TMP1, X87::EXPONENT_MASK);
}

DEF_OP(X87MayFlush) {
  // FZ or FIZ
  mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
  orr(W, TMP1, TMP1, TMP1, ARMEmitter::ShiftType::LSR, 24);
  and_(W, GetReg(Node), TMP1, 1);
}

DEF_OP(X87Arith) {
  const auto Op = IROp->C<IR::IROp_X87Arith>();
  const auto Dst = GetVReg(Node);
  const auto A = GetVReg(Op->A), B = GetVReg(Op->B);
  const auto Modes = GetReg(Op->Modes);
  const auto Handler = static_cast<Core::X87HandlerIndex>(Op->Handler);
  const bool Result64 = IROp->Size == IR::OpSize::i64Bit;
  const bool A64 = Op->ASize == IR::OpSize::i64Bit, B64 = Op->BSize == IR::OpSize::i64Bit;
  const bool InDouble = Result64 || A64 || B64;

  X87HandlerCall Call {
    .Handler = Handler,
    .Descriptor = X87::MakeDescriptor(Op->Slot, Result64, A64, Op->ATagged, B64, Op->BTagged),
    .A = A,
    .B = B,
    .Result = Dst,
  };

  const auto Compute = [&](ARMEmitter::VRegister To, ARMEmitter::VRegister Left, ARMEmitter::VRegister Right) {
    const auto Size = ScalarSize(InDouble);
    switch (Handler) {
    case Core::X87HANDLER_ADD: fadd(Size, To, Left, Right); break;
    case Core::X87HANDLER_SUB: fsub(Size, To, Left, Right); break;
    case Core::X87HANDLER_MUL: fmul(Size, To, Left, Right); break;
    case Core::X87HANDLER_DIV: fdiv(Size, To, Left, Right); break;
    case Core::X87HANDLER_SQRT: fsqrt(Size, To, Left); break;
    default: ERROR_AND_DIE_FMT("Not an arithmetic x87 handler: {}", ToUnderlying(Handler));
    }
  };

  if (A64 == InDouble && B64 == InDouble && Result64 == InDouble) {
    // The handler still needs an operand whose register the result takes
    if (Dst == A || Dst == B) {
      fmov(VTMP1.D(), Dst.D());
      Call.A = Dst == A ? VTMP1 : A;
      Call.B = Dst == B ? VTMP1 : B;
    }
    Compute(Dst, A, B);
    CheckX87Exponent(Dst, Result64, Modes, &Call.Entry);
    ReturnFromX87Handler(std::move(Call));
    return;
  }

  if (!Op->MayFlush.IsInvalid()) {
    cbnz_OrRestart(W, GetReg(Op->MayFlush), &Call.Entry);
  }

  auto Left = A, Right = B;
  if (!A64) {
    X87FloatToDouble(VTMP1, A);
    Left = VTMP1;
  }
  if (A == B) {
    Right = Left;
  } else if (!B64) {
    X87FloatToDouble(VTMP2, B);
    Right = VTMP2;
  }
  Compute(VTMP1, Left, Right);

  if (!Result64) {
    // Rounding twice is wrong only when the first result is half way between two floats and was itself rounded
    fmov(X, TMP1, VTMP1.D());
    and_(X, TMP1, TMP1, 0x1FFF'FFFF);
    eor(X, TMP1, TMP1, 0x1000'0000);
    cbz_OrRestart(X, TMP1, &Call.Entry);
    X87DoubleToFloat(VTMP1, VTMP1);
  }
  CheckX87Exponent(VTMP1, Result64, Modes, &Call.Entry);
  fmov(Dst.D(), VTMP1.D());
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87Round) {
  const auto Op = IROp->C<IR::IROp_X87Round>();
  const auto Dst = GetVReg(Node), Src = GetVReg(Op->Src);
  const bool Is64 = IROp->Size == IR::OpSize::i64Bit;

  X87HandlerCall Call {
    .Handler = Core::X87HANDLER_ROUND,
    .Descriptor = X87::MakeDescriptor(Op->Slot, Is64, Is64, Op->Tagged, false, false),
    .A = Src,
    .Result = Dst,
  };

  CheckX87NotNaN(Src, Is64, &Call.Entry);
  ARMEmitter::ForwardLabel Nearest, Done;
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(W, TMP1, TMP1, 10, 2);
  (void)cbz(W, TMP1, &Nearest);
  eor(W, TMP1, TMP1, 3);
  cbnz_OrRestart(W, TMP1, &Call.Entry);
  frintz(ScalarSize(Is64), Dst, Src);
  (void)b(&Done);
  (void)Bind(&Nearest);
  frintn(ScalarSize(Is64), Dst, Src);
  (void)Bind(&Done);
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87Compare) {
  const auto Op = IROp->C<IR::IROp_X87Compare>();
  const auto Dst = GetReg(Node);
  const auto A = GetVReg(Op->A), B = GetVReg(Op->B);
  const bool A64 = Op->ASize == IR::OpSize::i64Bit, B64 = Op->BSize == IR::OpSize::i64Bit;
  const bool InDouble = A64 || B64;

  X87HandlerCall Call {
    .Handler = Core::X87HANDLER_COMPARE,
    .Descriptor = X87::MakeDescriptor(0, false, A64, Op->ATagged, B64, Op->BTagged),
    .A = A,
    .B = B,
    .Result = Dst,
  };

  if (!Op->MayFlush.IsInvalid()) {
    cbnz_OrRestart(W, GetReg(Op->MayFlush), &Call.Entry);
  }

  auto Left = A, Right = B;
  if (A64 != InDouble) {
    X87FloatToDouble(VTMP1, A);
    Left = VTMP1;
  } else if (B64 != InDouble) {
    X87FloatToDouble(VTMP2, B);
    Right = VTMP2;
  }

  // At most one side is in a temporary, and the second comparison is its last use
  const auto First = Left == VTMP1 ? VTMP2 : VTMP1;
  const auto Second = Left == VTMP1 ? VTMP1 : VTMP2;
  fcmge(ScalarSize(InDouble), First, Left, Right);
  fcmge(ScalarSize(InDouble), Second, Right, Left);
  fmov(W, TMP1, First.S());
  fmov(W, TMP2, Second.S());
  orr(W, TMP3, TMP1, TMP2);
  cbz_OrRestart(W, TMP3, &Call.Entry);

  // Both: equal. Only the second: less.
  static_assert(IR::FCMP_FLAG_EQ == 0 && IR::FCMP_FLAG_LT == 1);
  add(W, TMP1, TMP1, 2);
  and_(W, Dst, TMP1, TMP2);
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87ToFloat) {
  const auto Op = IROp->C<IR::IROp_X87ToFloat>();
  const auto Dst = GetVReg(Node), Src = GetVReg(Op->Src);
  const bool Dst64 = IROp->Size == IR::OpSize::i64Bit;
  const bool Src64 = Op->SrcSize == IR::OpSize::i64Bit;

  X87HandlerCall Call {
    .Handler = Dst64 ? Core::X87HANDLER_TO_F64 : Core::X87HANDLER_TO_F32,
    .Descriptor = X87::MakeDescriptor(0, Dst64, Src64, Op->Tagged, false, false),
    .A = Src,
    .Result = Dst,
  };

  if (Src64 && !Dst64) {
    X87DoubleToFloat(VTMP1, Src);
    CheckX87Exponent(VTMP1, false, GetReg(Op->Modes), &Call.Entry);
    fmov(Dst.S(), VTMP1.S());
    ReturnFromX87Handler(std::move(Call));
    return;
  }

  if (!Op->MayFlush.IsInvalid()) {
    cbnz_OrRestart(W, GetReg(Op->MayFlush), &Call.Entry);
  }
  CheckX87NotNaN(Src, Src64, &Call.Entry);
  if (Dst64 && !Src64) {
    X87FloatToDouble(Dst, Src);
  } else if (Dst != Src) {
    fmov(Dst.D(), Src.D());
  }
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87ToInt) {
  const auto Op = IROp->C<IR::IROp_X87ToInt>();
  const auto Dst = GetReg(Node);
  const auto Src = GetVReg(Op->Src);
  const bool Src64 = Op->SrcSize == IR::OpSize::i64Bit;
  const auto Size = IROp->Size;
  const auto DstSize = Size == IR::OpSize::i64Bit ? X : W;

  const auto Handler = Size == IR::OpSize::i64Bit ? (Op->Truncate ? Core::X87HANDLER_TRUNCATE_TO_I64 : Core::X87HANDLER_TO_I64) :
                       Size == IR::OpSize::i32Bit ? (Op->Truncate ? Core::X87HANDLER_TRUNCATE_TO_I32 : Core::X87HANDLER_TO_I32) :
                                                    (Op->Truncate ? Core::X87HANDLER_TRUNCATE_TO_I16 : Core::X87HANDLER_TO_I16);
  X87HandlerCall Call {
    .Handler = Handler,
    .Descriptor = X87::MakeDescriptor(0, false, Src64, Op->Tagged, false, false),
    .A = Src,
    .Result = Dst,
  };

  // Below 2^(bits - 2) no rounding can overflow
  if (Src64) {
    fmov(X, TMP1, Src.D());
    ubfx(X, TMP1, TMP1, 52, 11);
  } else {
    fmov(W, TMP1, Src.S());
    ubfx(W, TMP1, TMP1, 23, 8);
  }
  sub(W, TMP1, TMP1, (Src64 ? 1023 : 127) + IR::OpSizeAsBits(Size) - 2);
  tbz_OrRestart(TMP1, 31, &Call.Entry);

  const auto Convert = [&](bool ToZero) {
    if (ToZero) {
      Src64 ? fcvtzs(DstSize, Dst, Src.D()) : fcvtzs(DstSize, Dst, Src.S());
    } else {
      Src64 ? fcvtns(DstSize, Dst, Src.D()) : fcvtns(DstSize, Dst, Src.S());
    }
  };
  if (Op->Truncate) {
    Convert(true);
  } else {
    ARMEmitter::ForwardLabel Nearest, Done;
    ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(W, TMP1, TMP1, 10, 2);
    (void)cbz(W, TMP1, &Nearest);
    eor(W, TMP1, TMP1, 3);
    cbnz_OrRestart(W, TMP1, &Call.Entry);
    Convert(true);
    (void)b(&Done);
    (void)Bind(&Nearest);
    Convert(false);
    (void)Bind(&Done);
  }
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87Box) {
  const auto Op = IROp->C<IR::IROp_X87Box>();
  const auto Dst = GetVReg(Node), Src = GetVReg(Op->Src);
  const bool Src64 = Op->SrcSize == IR::OpSize::i64Bit;

  X87HandlerCall Call {
    .Handler = Core::X87HANDLER_BOX,
    .Descriptor = X87::MakeDescriptor(0, false, Src64, Op->Tagged, false, false),
    .A = Src,
    .Result = Dst,
  };

  const auto Bits = TMP1, Exponent = TMP2, Scratch = TMP3;
  if (Src64) {
    fmov(X, Bits, Src.D());
    ubfx(X, Exponent, Bits, 52, 11);
    add(W, Scratch, Exponent, 1);
    and_(W, Scratch, Scratch, 0x7FE);
  } else {
    fmov(W, Bits, Src.S());
    ubfx(W, Exponent, Bits, 23, 8);
    add(W, Scratch, Exponent, 1);
    and_(W, Scratch, Scratch, 0xFE);
  }
  cbz_OrRestart(W, Scratch, &Call.Entry);
  if (Src64) {
    add(W, Exponent, Exponent, 0x3000);
    add(W, Exponent, Exponent, 0xC00);
    lsr(X, Scratch, Bits, 63);
    lsl(X, Bits, Bits, 11);
  } else {
    add(W, Exponent, Exponent, 0x3000);
    add(W, Exponent, Exponent, 0xF80);
    lsr(W, Scratch, Bits, 31);
    lsl(X, Bits, Bits, 40);
  }
  orr(X, Bits, Bits, 1ULL << 63);
  orr(W, Exponent, Exponent, Scratch, ARMEmitter::ShiftType::LSL, 15);
  BoxX87(Dst, Bits, Exponent);
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87Unbox) {
  const auto Op = IROp->C<IR::IROp_X87Unbox>();
  const auto Dst = GetVReg(Node), Src = GetVReg(Op->Src);
  const bool Dst64 = IROp->Size == IR::OpSize::i64Bit;

  X87HandlerCall Call {
    .Handler = Core::X87HANDLER_UNBOX,
    .Descriptor = X87::MakeDescriptor(Op->Slot, Dst64, false, false, false, false),
    .A = Src,
    .Result = Dst,
  };

  // Exponents within 512 of one, or 64 for a float, are told by their top bits
  const uint32_t RangeBits = Dst64 ? 10 : 7;
  const uint32_t DroppedBits = Dst64 ? 11 : 40;
  const uint32_t FractionBits = Dst64 ? 52 : 23;
  const auto Significand = TMP1, SignExponent = TMP2, Range = TMP3, Low = TMP4;
  fmov(X, Significand, Src.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExponent, Src, 4);
  // The leading bit set and those a host float drops clear
  ror(X, Low, Significand, 63);
  and_(X, Low, Low, (1ULL << (DroppedBits + 1)) - 1);
  eor(X, Low, Low, 1);
  add(W, Range, SignExponent, 1U << (RangeBits - 1));
  ubfx(W, Range, Range, RangeBits, 15 - RangeBits);
  eor(W, Range, Range, 0x4000 >> RangeBits);
  orr(X, Low, Low, Range);
  cbnz_OrRestart(X, Low, &Call.Entry);

  ubfx(X, Significand, Significand, DroppedBits, FractionBits);
  // The two biases differ by a half of the host's exponent range
  add(W, Range, SignExponent, 1U << RangeBits);
  bfi(X, Significand, Range, FractionBits, RangeBits + 1);
  lsr(W, SignExponent, SignExponent, 15);
  bfi(X, Significand, SignExponent, FractionBits + RangeBits + 1, 1);
  if (Dst64) {
    fmov(X, Dst.D(), Significand);
  } else {
    fmov(W, Dst.S(), Significand);
  }
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(X87Negate) {
  const auto Op = IROp->C<IR::IROp_X87Negate>();
  const auto Dst = GetVReg(Node), Src = GetVReg(Op->Src);
  const bool Is64 = IROp->Size == IR::OpSize::i64Bit;
  if (!HostSupportsAFP) {
    fneg(ScalarSize(Is64), Dst, Src);
    return;
  }
  // With FPCR.AH fneg leaves a NaN alone
  if (Is64) {
    movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.D(), ~0ULL);
    shl(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, VTMP1, 63);
  } else {
    movi(ARMEmitter::SubRegSize::i32Bit, VTMP1.D(), 0x80, 24);
  }
  eor(Dst.D(), Src.D(), VTMP1.D());
}

DEF_OP(X87Abs) {
  const auto Op = IROp->C<IR::IROp_X87Abs>();
  const auto Dst = GetVReg(Node), Src = GetVReg(Op->Src);
  const bool Is64 = IROp->Size == IR::OpSize::i64Bit;
  if (!HostSupportsAFP) {
    fabs(ScalarSize(Is64), Dst, Src);
    return;
  }
  if (Is64) {
    shl(ARMEmitter::ScalarRegSize::i64Bit, VTMP1, Src, 1);
    ushr(ARMEmitter::ScalarRegSize::i64Bit, Dst, VTMP1, 1);
  } else {
    movi(ARMEmitter::SubRegSize::i32Bit, VTMP1.D(), 0x80, 24);
    bic(Dst.D(), Src.D(), VTMP1.D());
  }
}

DEF_OP(X87FromInt) {
  const auto Op = IROp->C<IR::IROp_X87FromInt>();
  const auto Dst = GetVReg(Node);
  const auto Src = GetReg(Op->Src);
  if (Op->SrcSize == IR::OpSize::i32Bit) {
    scvtf(W, Dst.D(), Src);
    return;
  }
  if (Op->SrcSize == IR::OpSize::i16Bit) {
    sxth(W, TMP1, Src);
    scvtf(W, Dst.D(), TMP1);
    return;
  }

  X87HandlerCall Call {
    .Handler = Core::X87HANDLER_FROM_I64,
    .Descriptor = X87::MakeDescriptor(Op->Slot, true, false, false, false, false),
    .Integer = Src,
    .Result = Dst,
  };
  // Zero or minus one above 53 bits
  asr(X, TMP1, Src, 53);
  add(X, TMP1, TMP1, 1);
  lsr(X, TMP1, TMP1, 1);
  cbnz_OrRestart(X, TMP1, &Call.Entry);
  scvtf(X, Dst.D(), Src);
  ReturnFromX87Handler(std::move(Call));
}

DEF_OP(F80FromInt) {
  const auto Op = IROp->C<IR::IROp_F80FromInt>();
  auto Value = GetReg(Op->Src);
  if (Op->SrcSize == IR::OpSize::i16Bit) {
    sxth(X, TMP1, Value);
    Value = TMP1;
  } else if (Op->SrcSize == IR::OpSize::i32Bit) {
    sxtw(TMP1, Value.W());
    Value = TMP1;
  }

  const auto Magnitude = TMP1, Sign = TMP2, Zeros = TMP3, Exponent = TMP4;
  asr(X, Sign, Value, 63);
  eor(X, Magnitude, Value, Sign);
  sub(X, Magnitude, Magnitude, Sign);
  clz(X, Zeros, Magnitude);
  lslv(X, Magnitude, Magnitude, Zeros);
  LoadConstant(X, Exponent, 0x3FFF + 63);
  sub(X, Exponent, Exponent, Zeros);
  // 64 zeros: a zero has no exponent
  lsr(X, Zeros, Zeros, 6);
  sub(X, Zeros, Zeros, 1);
  and_(X, Exponent, Exponent, Zeros);
  and_(X, Sign, Sign, 0x8000);
  orr(X, Exponent, Exponent, Sign);
  BoxX87(GetVReg(Node), Magnitude, Exponent);
}
} // namespace FEXCore::CPU
