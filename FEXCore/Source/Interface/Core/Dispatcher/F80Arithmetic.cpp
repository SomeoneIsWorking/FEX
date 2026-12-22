// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
desc: x87 arithmetic on ordinary 80-bit values, falling through to softfloat for the rest
$end_info$
*/

#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/IR/IR.h"

#include <FEXCore/Core/CoreState.h>

#include <array>

// Each routine takes and returns what the softfloat handler behind it does: operands in VTMP1 and VTMP2, the
// handler in TMP4. It branches to `Slow` with those untouched for anything it does not compute itself.
//
// Significands are worked on as 64-bit integers with a sticky lowest bit and rounded once, to nearest even, at
// the precision in the control word: 24 or 53 bits. The lowest rounding position is bit 11, so the sticky bit
// never takes part in a result.

namespace FEXCore::CPU {
namespace {
#ifndef ARCHITECTURE_arm64ec
  // Allocated dynamically in both 32-bit and 64-bit code, so they never hold guest state
  constexpr std::array<ARMEmitter::XRegister, 4> WORK = {ARMEmitter::XReg::x20, ARMEmitter::XReg::x21, ARMEmitter::XReg::x22,
                                                         ARMEmitter::XReg::x23};
#else
  constexpr std::array<ARMEmitter::XRegister, 4> WORK = {ARMEmitter::XReg::x6, ARMEmitter::XReg::x7, ARMEmitter::XReg::x14, ARMEmitter::XReg::x15};
#endif

  constexpr auto X = ARMEmitter::Size::i64Bit;
  constexpr auto W = ARMEmitter::Size::i32Bit;
  constexpr auto ZR = ARMEmitter::Reg::zr;
  using CC = ARMEmitter::Condition;

  constexpr uint32_t J_BIT = 63;
  constexpr uint32_t SIGN_BIT = 15;
  constexpr uint64_t EXPONENT = 0x7FFF;
} // namespace

void Dispatcher::EnterF80() {
  stp<ARMEmitter::IndexType::PRE>(WORK[0], WORK[1], ARMEmitter::Reg::rsp, -32);
  stp<ARMEmitter::IndexType::OFFSET>(WORK[2], WORK[3], ARMEmitter::Reg::rsp, 16);
  SaveNZCV();
}

void Dispatcher::LeaveF80() {
  RestoreNZCV();
  ldp<ARMEmitter::IndexType::OFFSET>(WORK[2], WORK[3], ARMEmitter::Reg::rsp, 16);
  ldp<ARMEmitter::IndexType::POST>(WORK[0], WORK[1], ARMEmitter::Reg::rsp, 32);
}

void Dispatcher::SaveNZCV() {
  mrs(TMP1, ARMEmitter::SystemRegister::NZCV);
  str(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
}

void Dispatcher::RestoreNZCV() {
  ldr(TMP1.W(), STATE.R(), offsetof(FEXCore::Core::CpuStateFrame, State.flags[24]));
  msr(ARMEmitter::SystemRegister::NZCV, TMP1);
}

// Before EnterF80, so that 64-bit precision pays for nothing else. Leaves zero in TMP3 for 24 bits, two for 53.
void Dispatcher::BranchUnlessNearest24Or53(ARMEmitter::ForwardLabel* Softfloat) {
  ldrh(TMP3, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  ubfx(W, TMP3, TMP3, 8, 4); // rounding control above precision control
  and_(W, TMP2, TMP3, ~2U);
  (void)cbnz(W, TMP2, Softfloat);
}

// The value (-1)^SignExp[15] * Sig * 2^Exponent in VTMP1. Clobbers TMP1 and Scratch.
void Dispatcher::RoundF80(ARMEmitter::Register Sig, ARMEmitter::Register Exponent, ARMEmitter::Register SignExp,
                          ARMEmitter::Register Scratch, ARMEmitter::ForwardLabel* Slow) {
  // A result in the lowest or the highest exponent is softfloat's
  sub(X, TMP1, Exponent, 1);
  LoadConstant(X, Scratch, 0x7FFD);
  cmp(X, TMP1, Scratch);
  (void)b(CC::CC_HS, Slow);

  // Mask: the bits below the precision
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  tst(W, TMP1, 0x200);
  LoadConstant(X, TMP1, 0x7FF);
  LoadConstant(X, Scratch, 0xFF'FFFF'FFFFULL);
  csel(X, TMP1, TMP1, Scratch, CC::CC_NE);

  // Adds half a unit, less one lowest bit when the last kept bit is even
  add(X, Scratch, TMP1, 1);
  tst(X, Sig, Scratch);
  cset(X, Scratch, CC::CC_NE);
  add(X, Scratch, Scratch, TMP1, ARMEmitter::ShiftType::LSR, 1);
  adds(X, Sig, Sig, Scratch);
  cset(X, Scratch, CC::CC_CS);
  bic(X, Sig, Sig, TMP1);

  // A carry out leaves a zero significand of the next exponent
  add(X, Exponent, Exponent, Scratch);
  orr(X, Sig, Sig, Scratch, ARMEmitter::ShiftType::LSL, J_BIT);

  and_(W, SignExp, SignExp, 1U << SIGN_BIT);
  orr(W, Exponent, Exponent, SignExp);
  fmov(X, VTMP1.D(), Sig);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, Exponent);
}

// A zero in VTMP1 with the sign of an 80-bit value's sign and exponent, which is clobbered
void Dispatcher::EmitSignedZero(ARMEmitter::Register SignExp) {
  and_(W, SignExp, SignExp, 1U << SIGN_BIT);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);
  ins(ARMEmitter::SubRegSize::i16Bit, VTMP1, 4, SignExp);
}

void Dispatcher::EmitF80AddSub(bool Subtract) {
  ARMEmitter::ForwardLabel Slow, Softfloat, LargerNotNormal, SmallerNotNormal, Minus, Exact, Cancelled, Round, Done;
  ARMEmitter::BackwardLabel Align;

  const auto SigA = WORK[0], SignExpA = WORK[1], SigB = WORK[2], SignExpB = WORK[3];

  BranchUnlessNearest24Or53(&Softfloat);
  EnterF80();

  fmov(X, SigA, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpA, VTMP1, 4);
  fmov(X, SigB, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpB, VTMP2, 4);
  if (Subtract) {
    eor(W, SignExpB, SignExpB, 1U << SIGN_BIT);
  }

  // The larger magnitude goes first, so its sign is the result's
  and_(W, TMP2, SignExpA, EXPONENT);
  and_(W, TMP3, SignExpB, EXPONENT);
  cmp(X, SigA, SigB);
  sbcs(X, ZR, TMP2, TMP3);
  const auto SignExpL = TMP1, SigL = WORK[1], SigS = WORK[2], SignExpS = WORK[3];
  csel(X, SignExpL, SignExpA, SignExpB, CC::CC_HS);
  csel(X, SignExpS, SignExpB, SignExpA, CC::CC_HS);
  csel(X, SigL, SigA, SigB, CC::CC_HS);
  csel(X, SigS, SigB, SigA, CC::CC_HS);

  const auto Signs = TMP2, Exponent = TMP3, Distance = WORK[0], Shifted = WORK[3], Sticky = WORK[0];
  and_(W, Exponent, SignExpL, EXPONENT);
  (void)tbz(SigL, J_BIT, &LargerNotNormal);
  and_(W, Distance, SignExpS, EXPONENT);
  eor(W, Signs, SignExpL, SignExpS);
  // Infinities and NaNs
  add(W, Shifted, Exponent, 1);
  (void)tbnz(Shifted, SIGN_BIT, &Slow);
  (void)tbz(SigS, J_BIT, &SmallerNotNormal);
  (void)cbz(W, Distance, &Slow);
  (void)Bind(&Align);

  // Aligns the smaller; what is shifted out is only kept as sticky
  sub(X, Distance, Exponent, Distance);
  lsrv(X, Shifted, SigS, Distance);
  cmp(X, Distance, 63);
  csel(X, Shifted, Shifted, ZR, CC::CC_LS);
  lslv(X, Distance, Shifted, Distance);
  cmp(X, Distance, SigS);
  cset(X, Sticky, CC::CC_NE);
  (void)tbnz(Signs, SIGN_BIT, &Minus);

  const auto Carry = SigS;
  adds(X, SigL, SigL, Shifted);
  cset(X, Carry, CC::CC_CS);
  and_(X, Shifted, SigL, Carry);
  orr(X, Sticky, Sticky, Shifted);
  lsrv(X, SigL, SigL, Carry);
  orr(X, SigL, SigL, Carry, ARMEmitter::ShiftType::LSL, J_BIT);
  add(X, Exponent, Exponent, Carry);
  (void)b(&Round);

  (void)Bind(&Minus);
  sub(X, SigL, SigL, Shifted);
  sub(X, SigL, SigL, Sticky);
  const auto Zeros = Shifted;
  clz(X, Zeros, SigL);
  (void)cbz(X, Sticky, &Exact);
  // Below a longer shift the lost bits themselves would be needed
  cmp(X, Zeros, 1);
  (void)b(CC::CC_HI, &Slow);
  (void)Bind(&Exact);
  (void)cbz(X, SigL, &Cancelled);
  lslv(X, SigL, SigL, Zeros);
  sub(X, Exponent, Exponent, Zeros);

  (void)Bind(&Round);
  orr(X, SigL, SigL, Sticky);
  mov(X, TMP2, SignExpL);
  RoundF80(SigL, Exponent, TMP2, Shifted, &Slow);
  (void)b(&Done);

  // A true zero has nothing to align
  (void)Bind(&SmallerNotNormal);
  orr(X, Shifted, SigS, Distance);
  (void)cbnz(X, Shifted, &Slow);
  (void)b(&Align);

  // Two true zeros make a negative one only when both are
  (void)Bind(&LargerNotNormal);
  orr(X, TMP2, SigL, Exponent);
  orr(X, TMP2, TMP2, SigS);
  (void)cbnz(X, TMP2, &Slow);
  and_(W, TMP2, SignExpL, SignExpS);
  EmitSignedZero(TMP2);
  (void)b(&Done);

  (void)Bind(&Cancelled);
  movi(ARMEmitter::SubRegSize::i64Bit, VTMP1.Q(), 0);

  (void)Bind(&Done);
  LeaveF80();
  ret();

  (void)Bind(&Slow);
  LeaveF80();
  (void)Bind(&Softfloat);
}

void Dispatcher::EmitF80Mul() {
  ARMEmitter::ForwardLabel Slow, Softfloat, NotNormal, BIsZero, Zero, Done;
  const auto SigA = WORK[0], SignExpA = WORK[1], SigB = WORK[2], SignExpB = WORK[3];

  BranchUnlessNearest24Or53(&Softfloat);
  EnterF80();

  fmov(X, SigA, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpA, VTMP1, 4);
  fmov(X, SigB, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpB, VTMP2, 4);

  // Infinities and NaNs
  const auto ExpA = TMP2, Exponent = TMP3;
  and_(W, ExpA, SignExpA, EXPONENT);
  and_(W, Exponent, SignExpB, EXPONENT);
  add(W, TMP1, ExpA, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);
  add(W, TMP1, Exponent, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);

  // Both leading bits, and neither exponent zero
  const auto SignExp = SignExpA;
  eor(W, SignExp, SignExpA, SignExpB);
  and_(X, TMP1, SigA, SigB);
  (void)tbz(TMP1, J_BIT, &NotNormal);
  (void)cbz(W, ExpA, &Slow);
  (void)cbz(W, Exponent, &Slow);

  const auto High = SigA, Low = SigB, Shift = SignExpB;
  umulh(TMP1, SigA, SigB);
  mul(X, Low, SigA, SigB);
  add(X, Exponent, Exponent, ExpA);
  LoadConstant(X, Shift, 0x3FFE);
  sub(X, Exponent, Exponent, Shift);

  // The product of two leading ones has its own in one of the two top bits
  lsr(X, Shift, TMP1, J_BIT);
  eor(X, Shift, Shift, 1);
  lslv(X, High, TMP1, Shift);
  sub(X, Exponent, Exponent, Shift);
  cmp(X, Low, 0);
  cset(X, Low, CC::CC_NE);
  orr(X, High, High, Low);
  RoundF80(High, Exponent, SignExp, Low, &Slow);
  (void)b(&Done);

  // Zero times anything finite that is not denormal or unnormal
  (void)Bind(&NotNormal);
  orr(X, TMP1, SigA, ExpA);
  (void)cbnz(X, TMP1, &BIsZero);
  // A is zero: B is zero too, or normal
  orr(X, TMP1, SigB, Exponent);
  (void)cbz(X, TMP1, &Zero);
  (void)tbz(SigB, J_BIT, &Slow);
  (void)cbz(W, Exponent, &Slow);
  (void)b(&Zero);

  (void)Bind(&BIsZero);
  orr(X, TMP1, SigB, Exponent);
  (void)cbnz(X, TMP1, &Slow);
  (void)tbz(SigA, J_BIT, &Slow);
  (void)cbz(W, ExpA, &Slow);

  (void)Bind(&Zero);
  EmitSignedZero(SignExp);

  (void)Bind(&Done);
  LeaveF80();
  ret();

  (void)Bind(&Slow);
  LeaveF80();
  (void)Bind(&Softfloat);
}

// Stores to memory as a float or a double round the 80-bit value to nearest whatever the precision control says
void Dispatcher::EmitF80ToFloat(bool Double) {
  ARMEmitter::ForwardLabel Slow, NotNormal, Done;
  const auto Size = Double ? X : W;
  const uint32_t Dropped = Double ? 11 : 40;
  const uint32_t Fraction = Double ? 52 : 23;
  const uint32_t Bias = Double ? 0x3C00 : 0x3F80;
  const uint32_t Highest = Double ? 0x7FE : 0xFE;

  SaveNZCV();
  ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
  tst(W, TMP1, 0xC00);
  (void)b(CC::CC_NE, &Slow);

  const auto Sig = TMP1, SignExp = TMP2, Exponent = TMP3;
  fmov(X, Sig, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExp, VTMP1, 4);

  // Room for a carry above and a normal result below
  and_(W, Exponent, SignExp, EXPONENT);
  sub(W, Exponent, Exponent, (Bias + 1) >> 12, true);
  sub(W, Exponent, Exponent, (Bias + 1) & 0xFFF);
  cmp(W, Exponent, Highest - 1);
  (void)b(CC::CC_HS, &NotNormal);
  (void)tbz(Sig, J_BIT, &Slow);

  // Half a unit, less one lowest bit when the last kept bit is even
  ubfx(X, Exponent, Sig, Dropped, 1);
  cmp(X, Exponent, 1);
  LoadConstant(X, Exponent, (1ULL << (Dropped - 1)) - 1);
  adcs(X, Sig, Sig, Exponent);

  and_(W, Exponent, SignExp, EXPONENT);
  adc(W, Exponent, Exponent, ZR);
  sub(W, Exponent, Exponent, Bias >> 12, true);
  sub(W, Exponent, Exponent, Bias & 0xFFF);
  ubfx(X, Sig, Sig, Dropped, Fraction);
  orr(X, Sig, Sig, Exponent, ARMEmitter::ShiftType::LSL, Fraction);
  lsr(W, SignExp, SignExp, SIGN_BIT);
  orr(X, Sig, Sig, SignExp, ARMEmitter::ShiftType::LSL, Double ? 63 : 31);
  if (Double) {
    fmov(Size, VTMP1.D(), Sig);
  } else {
    fmov(Size, VTMP1.S(), Sig);
  }
  (void)b(&Done);

  (void)Bind(&NotNormal);
  and_(W, Exponent, SignExp, EXPONENT);
  orr(X, Sig, Sig, Exponent);
  (void)cbnz(X, Sig, &Slow);
  lsr(W, SignExp, SignExp, SIGN_BIT);
  lsl(X, SignExp, SignExp, Double ? 63 : 31);
  if (Double) {
    fmov(Size, VTMP1.D(), SignExp);
  } else {
    fmov(Size, VTMP1.S(), SignExp);
  }

  (void)Bind(&Done);
  RestoreNZCV();
  ret();

  (void)Bind(&Slow);
  RestoreNZCV();
}

void Dispatcher::BranchUnlessHostRoundsToNearest(ARMEmitter::ForwardLabel* Slow) {
  // The guest's SSE rounding mode is the host's
  mrs(TMP1, ARMEmitter::SystemRegister::FPCR);
  tst(W, TMP1, 0xC00000);
  (void)b(CC::CC_NE, Slow);
}

// Divides or takes the root of the significands alone, as doubles near one: every result is a normal double,
// correctly rounded to 53 bits, and stays so when rounded again to 24 as long as the operands have 24.
void Dispatcher::EmitF80Div() {
  ARMEmitter::ForwardLabel Slow, Softfloat, NotNormal, Done;
  const auto SigA = WORK[0], SignExpA = WORK[1], SigB = WORK[2], SignExpB = WORK[3];

  BranchUnlessNearest24Or53(&Softfloat);
  EnterF80();
  cmp(W, TMP3, 0);
  LoadConstant(X, TMP2, 0xFF'FFFF'FFFFULL);
  LoadConstant(X, TMP3, 0x7FF);
  csel(X, TMP2, TMP2, TMP3, CC::CC_EQ);

  fmov(X, SigA, VTMP1.D());
  fmov(X, SigB, VTMP2.D());
  orr(X, TMP3, SigA, SigB);
  tst(X, TMP3, TMP2);
  (void)b(CC::CC_NE, &Slow);
  BranchUnlessHostRoundsToNearest(&Slow);

  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpA, VTMP1, 4);
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpB, VTMP2, 4);
  const auto ExpB = TMP2, Exponent = TMP3;
  and_(W, Exponent, SignExpA, EXPONENT);
  and_(W, ExpB, SignExpB, EXPONENT);
  add(W, TMP1, Exponent, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);
  add(W, TMP1, ExpB, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);
  (void)tbz(SigB, J_BIT, &Slow);
  (void)cbz(W, ExpB, &Slow);
  const auto SignExp = SignExpA;
  eor(W, SignExp, SignExpA, SignExpB);
  (void)tbz(SigA, J_BIT, &NotNormal);
  (void)cbz(W, Exponent, &Slow);

  // The operands are given up below, so the exponent has to be in range before
  LoadConstant(X, TMP1, 0x3FFF);
  sub(X, Exponent, Exponent, ExpB);
  add(X, Exponent, Exponent, TMP1);
  sub(X, TMP1, Exponent, 2);
  LoadConstant(X, SignExpB, 0x7FFB);
  cmp(X, TMP1, SignExpB);
  (void)b(CC::CC_HS, &Slow);

  LoadConstant(X, TMP1, 0x3FF0'0000'0000'0000ULL);
  ubfx(X, SigA, SigA, 11, 52);
  ubfx(X, SigB, SigB, 11, 52);
  orr(X, SigA, SigA, TMP1);
  orr(X, SigB, SigB, TMP1);
  fmov(X, VTMP1.D(), SigA);
  fmov(X, VTMP2.D(), SigB);
  fdiv(VTMP1.D(), VTMP1.D(), VTMP2.D());
  RoundDoubleToF80(SigA, Exponent, SignExp, SigB, &Slow);
  (void)b(&Done);

  // Zero divided by a normal value
  (void)Bind(&NotNormal);
  orr(X, TMP1, SigA, Exponent);
  (void)cbnz(X, TMP1, &Slow);
  EmitSignedZero(SignExp);

  (void)Bind(&Done);
  LeaveF80();
  ret();

  (void)Bind(&Slow);
  LeaveF80();
  (void)Bind(&Softfloat);
}

void Dispatcher::EmitF80Sqrt() {
  ARMEmitter::ForwardLabel Slow, Softfloat, NotNormal, Done;
  const auto Sig = WORK[0], SignExp = WORK[1], Scratch = WORK[2];

  BranchUnlessNearest24Or53(&Softfloat);
  EnterF80();
  cmp(W, TMP3, 0);
  LoadConstant(X, TMP2, 0xFF'FFFF'FFFFULL);
  LoadConstant(X, TMP3, 0x7FF);
  csel(X, TMP2, TMP2, TMP3, CC::CC_EQ);

  fmov(X, Sig, VTMP1.D());
  tst(X, Sig, TMP2);
  (void)b(CC::CC_NE, &Slow);
  BranchUnlessHostRoundsToNearest(&Slow);

  umov<ARMEmitter::SubRegSize::i16Bit>(SignExp, VTMP1, 4);
  const auto Exponent = TMP3;
  and_(W, Exponent, SignExp, EXPONENT);
  (void)tbz(Sig, J_BIT, &NotNormal);
  (void)cbz(W, Exponent, &Slow);
  add(W, TMP1, Exponent, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);
  (void)tbnz(SignExp, SIGN_BIT, &Slow);

  // sqrt(m * 2^e) = sqrt(m * 2^(e & 1)) * 2^(e >> 1); the bias is odd
  LoadConstant(X, TMP1, 0x3FFF);
  sub(X, Exponent, Exponent, TMP1);
  and_(X, TMP2, Exponent, 1);
  asr(X, Exponent, Exponent, 1);
  add(X, Exponent, Exponent, TMP1);
  add(X, TMP2, TMP2, 0x3FF);
  ubfx(X, Sig, Sig, 11, 52);
  orr(X, Sig, Sig, TMP2, ARMEmitter::ShiftType::LSL, 52);
  fmov(X, VTMP1.D(), Sig);
  fsqrt(VTMP1.D(), VTMP1.D());
  RoundDoubleToF80(Sig, Exponent, SignExp, Scratch, &Slow);
  (void)b(&Done);

  // The root of a zero is that zero
  (void)Bind(&NotNormal);
  orr(X, TMP1, Sig, Exponent);
  (void)cbnz(X, TMP1, &Slow);

  (void)Bind(&Done);
  LeaveF80();
  ret();

  (void)Bind(&Slow);
  LeaveF80();
  (void)Bind(&Softfloat);
}

// The double in VTMP1, between a half and two, times 2^(Exponent - bias) as an 80-bit value in VTMP1
void Dispatcher::RoundDoubleToF80(ARMEmitter::Register Sig, ARMEmitter::Register Exponent, ARMEmitter::Register SignExp,
                                  ARMEmitter::Register Scratch, ARMEmitter::ForwardLabel* Slow) {
  fmov(X, Sig, VTMP1.D());
  lsr(X, Scratch, Sig, 52);
  sub(X, Scratch, Scratch, 0x3FF);
  add(X, Exponent, Exponent, Scratch);
  lsl(X, Sig, Sig, 11);
  orr(X, Sig, Sig, 1ULL << J_BIT);
  RoundF80(Sig, Exponent, SignExp, Scratch, Slow);
}

void Dispatcher::EmitF80Compare() {
  ARMEmitter::ForwardLabel Slow, ANotNormal, BNotNormal, SameSign, Pack;
  ARMEmitter::BackwardLabel CheckB, Compare;
  const auto SigA = WORK[0], SignExpA = WORK[1], SigB = WORK[2], SignExpB = WORK[3];

  EnterF80();
  fmov(X, SigA, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpA, VTMP1, 4);
  fmov(X, SigB, VTMP2.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExpB, VTMP2, 4);

  const auto ExpA = TMP2, ExpB = TMP3;
  and_(W, ExpA, SignExpA, EXPONENT);
  and_(W, ExpB, SignExpB, EXPONENT);
  (void)tbz(SigA, J_BIT, &ANotNormal);
  (void)cbz(W, ExpA, &Slow);
  add(W, TMP1, ExpA, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);
  (void)Bind(&CheckB);
  (void)tbz(SigB, J_BIT, &BNotNormal);
  (void)cbz(W, ExpB, &Slow);
  add(W, TMP1, ExpB, 1);
  (void)tbnz(TMP1, SIGN_BIT, &Slow);
  (void)Bind(&Compare);

  const auto Less = TMP2, Equal = TMP3;
  eor(W, TMP1, SignExpA, SignExpB);
  (void)tbz(TMP1, SIGN_BIT, &SameSign);
  // Of two signs the negative is less, unless both are zero
  orr(X, TMP1, SigA, SigB);
  cmp(X, TMP1, 0);
  cset(X, Equal, CC::CC_EQ);
  lsr(W, Less, SignExpA, SIGN_BIT);
  bic(X, Less, Less, Equal);
  (void)b(&Pack);

  (void)Bind(&SameSign);
  // Magnitudes; negative values order the other way round
  cmp(X, SigA, SigB);
  sbcs(X, ZR, ExpA, ExpB);
  cset(X, TMP1, CC::CC_LO);
  eor(X, SigA, SigA, SigB);
  eor(X, SignExpB, ExpA, ExpB);
  orr(X, SigA, SigA, SignExpB);
  cmp(X, SigA, 0);
  cset(X, Equal, CC::CC_EQ);
  eor(X, Less, TMP1, SignExpA, ARMEmitter::ShiftType::LSR, SIGN_BIT);
  bic(X, Less, Less, Equal);

  (void)Bind(&Pack);
  lsl(X, TMP2, Less, IR::FCMP_FLAG_LT);
  orr(X, TMP2, TMP2, Equal, ARMEmitter::ShiftType::LSL, IR::FCMP_FLAG_EQ);
  LeaveF80();
  mov(X, TMP1, TMP2);
  ret();

  (void)Bind(&ANotNormal);
  orr(X, TMP1, SigA, ExpA);
  (void)cbz(X, TMP1, &CheckB);
  (void)b(&Slow);
  (void)Bind(&BNotNormal);
  orr(X, TMP1, SigB, ExpB);
  (void)cbz(X, TMP1, &Compare);

  (void)Bind(&Slow);
  LeaveF80();
}

void Dispatcher::EmitF80ToInt(uint32_t Bits, bool Truncate) {
  ARMEmitter::ForwardLabel Slow, NotNormal, Zero, Done;
  const auto Sig = WORK[0], SignExp = WORK[1], Shift = WORK[2], Lost = WORK[3];

  EnterF80();
  // Nearest or toward zero
  const auto ToZero = TMP3;
  if (Truncate) {
    LoadConstant(X, ToZero, 1);
  } else {
    ldrh(TMP1, STATE, offsetof(FEXCore::Core::CPUState, FCW));
    ubfx(W, TMP1, TMP1, 10, 2);
    cmp(W, TMP1, 3);
    cset(X, ToZero, CC::CC_EQ);
    bic(W, TMP1, TMP1, ToZero, ARMEmitter::ShiftType::LSL, 0);
    bic(W, TMP1, TMP1, ToZero, ARMEmitter::ShiftType::LSL, 1);
    (void)cbnz(W, TMP1, &Slow);
  }

  fmov(X, Sig, VTMP1.D());
  umov<ARMEmitter::SubRegSize::i16Bit>(SignExp, VTMP1, 4);
  const auto Exponent = TMP2;
  and_(W, Exponent, SignExp, EXPONENT);
  (void)tbz(Sig, J_BIT, &NotNormal);
  (void)cbz(W, Exponent, &Slow);

  // Below 2^(Bits - 2) no rounding can overflow
  LoadConstant(X, TMP1, 0x3FFF + Bits - 2);
  cmp(X, Exponent, TMP1);
  (void)b(CC::CC_HS, &Slow);
  LoadConstant(X, TMP1, 0x3FFE);
  cmp(X, Exponent, TMP1);
  (void)b(CC::CC_LO, &Zero);

  // Shifts all but the half bit away, then that
  LoadConstant(X, TMP1, 0x403D);
  sub(X, Shift, TMP1, Exponent);
  const auto Value = TMP2;
  lsrv(X, Value, Sig, Shift);
  lslv(X, Shift, Value, Shift);
  cmp(X, Shift, Sig);
  cset(X, Lost, CC::CC_NE);
  orr(X, Lost, Lost, Value, ARMEmitter::ShiftType::LSR, 1); // odd or past the half
  and_(X, Lost, Lost, Value);
  bic(X, Lost, Lost, ToZero);
  and_(X, Lost, Lost, 1);
  add(X, Value, Lost, Value, ARMEmitter::ShiftType::LSR, 1);
  tst(W, SignExp, 1U << SIGN_BIT);
  sub(X, Lost, ZR, Value);
  csel(X, Value, Lost, Value, CC::CC_NE);
  (void)b(&Done);

  (void)Bind(&NotNormal);
  orr(X, TMP1, Sig, Exponent);
  (void)cbnz(X, TMP1, &Slow);
  (void)Bind(&Zero);
  LoadConstant(X, Value, 0);

  (void)Bind(&Done);
  LeaveF80();
  mov(X, TMP1, Value);
  ret();

  (void)Bind(&Slow);
  LeaveF80();
}
} // namespace FEXCore::CPU
