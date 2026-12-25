// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/Core/Context.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <cstdint>
#include <cstring>
#include <windef.h>
#include <libloaderapi.h>
#include <winternl.h>

// Windows maps KUSER_SHARED_DATA at a fixed address that programs read directly. On hosts with no memory below 4GB, Wine keeps the
// page elsewhere and exports where.
namespace FEX::Windows::SharedDataPage {
static constexpr uint64_t GuestPage = 0x7ffe0000;

// Returns GuestPage if the page is where programs expect it.
static inline uint64_t QueryHostPage(HMODULE NtDll) {
  const auto Sym = reinterpret_cast<const uint64_t*>(GetProcAddress(NtDll, "__wine_user_shared_data"));
  return Sym ? *Sym : GuestPage;
}

struct LoadInst {
  uint8_t Size;    // Bytes per register
  uint8_t Count;   // Registers loaded
  uint8_t Extend;  // Bytes to sign extend to, zero for a zero extending load
  bool Vector;
};

// Decodes the loads without writeback. Size is zero for any other instruction.
static constexpr LoadInst DecodeLoad(uint32_t Inst) {
  const uint8_t SizeField = Inst >> 30;
  const uint8_t Opc = (Inst >> 22) & 0b11;
  const bool Vector = (Inst >> 26) & 1;

  if ((Inst & 0x3fff'fc00) == 0x08df'fc00 ||  // LDAR
      (Inst & 0x3fff'fc00) == 0x38bf'c000) {  // LDAPR
    return {static_cast<uint8_t>(1U << SizeField), 1, 0, false};
  }

  if ((Inst & 0x3bc0'0000) == 0x2940'0000) { // LDP with an offset
    if (Vector) {
      return SizeField == 3 ? LoadInst {} : LoadInst {static_cast<uint8_t>(4U << SizeField), 2, 0, true};
    }
    return (SizeField & 1) ? LoadInst {} : LoadInst {static_cast<uint8_t>(SizeField ? 8 : 4), 2, 0, false};
  }

  const bool IsLoadStore = (Inst & 0x3b00'0000) == 0x3900'0000 || // Unsigned immediate
                           (Inst & 0x3b20'0c00) == 0x3800'0000 || // Unscaled immediate
                           (Inst & 0x3b20'0c00) == 0x3820'0800;   // Register offset
  const bool IsLDAPUR = (Inst & 0x3f20'0c00) == 0x1900'0000;
  if (!IsLoadStore && !IsLDAPUR) {
    return {};
  }

  if (Vector) {
    if (Opc == 0b01) {
      return {static_cast<uint8_t>(1U << SizeField), 1, 0, true};
    }
    return Opc == 0b11 && SizeField == 0 ? LoadInst {16, 1, 0, true} : LoadInst {};
  }

  const auto Size = static_cast<uint8_t>(1U << SizeField);
  switch (Opc) {
  case 0b01: return {Size, 1, 0, false};
  case 0b10: return Size < 8 ? LoadInst {Size, 1, 8, false} : LoadInst {}; // PRFM
  case 0b11: return Size < 4 ? LoadInst {Size, 1, 4, false} : LoadInst {};
  default: return {};
  }
}

static_assert(DecodeLoad(0xf940'0020).Size == 8);                                                 // ldr x0, [x1]
static_assert(DecodeLoad(0xb841'0020).Size == 4);                                                 // ldur w0, [x1, #16]
static_assert(DecodeLoad(0x3862'6820).Size == 1);                                                 // ldrb w0, [x1, x2]
static_assert(DecodeLoad(0xb980'0020).Extend == 8 && DecodeLoad(0xb980'0020).Size == 4);          // ldrsw x0, [x1]
static_assert(DecodeLoad(0xf8bf'c020).Size == 8 && DecodeLoad(0xc8df'fc20).Size == 8);            // ldapr, ldar x0, [x1]
static_assert(DecodeLoad(0x9940'0020).Size == 4);                                                 // ldapur w0, [x1]
static_assert(DecodeLoad(0x3dc0'0020).Size == 16 && DecodeLoad(0x3dc0'0020).Vector);              // ldr q0, [x1]
static_assert(DecodeLoad(0xa940'0820).Count == 2 && DecodeLoad(0xad40'0820).Size == 16);          // ldp x0, x2, [x1]; ldp q0, q2, [x1]
static_assert(!DecodeLoad(0xf900'0020).Size && !DecodeLoad(0xf840'8420).Size);                    // str x0, [x1]; ldr x0, [x1], #8
static_assert(!DecodeLoad(0xc85f'fc20).Size && !DecodeLoad(0xf8e0'0020).Size);                    // ldaxr x0, [x1]; ldaddal x0, x0, [x1]

// Finishes a load that faulted on the guest's page, for an address that wasn't known when its block was compiled.
static inline bool HandleLoad(uint64_t HostPage, uint64_t FaultAddress, uint64_t* GPRs, __uint128_t* FPRs, uint64_t* PC) {
  if (HostPage == GuestPage || FaultAddress - GuestPage >= FEXCore::Utils::FEX_PAGE_SIZE) {
    return false;
  }

  const uint32_t Inst = *reinterpret_cast<const uint32_t*>(*PC);
  const auto Load = DecodeLoad(Inst);
  const uint64_t Offset = FaultAddress - GuestPage;
  if (!Load.Size || Offset + Load.Size * Load.Count > FEXCore::Utils::FEX_PAGE_SIZE) {
    return false;
  }

  for (uint32_t i = 0; i < Load.Count; ++i) {
    const uint32_t Reg = (i ? Inst >> 10 : Inst) & 0x1f;
    // A single access, as another process updates the page.
    const uint64_t Src = HostPage + Offset + i * Load.Size;
    __uint128_t Value {};
    switch (Load.Size) {
    case 1: Value = *reinterpret_cast<const volatile uint8_t*>(Src); break;
    case 2: Value = *reinterpret_cast<const volatile uint16_t*>(Src); break;
    case 4: Value = *reinterpret_cast<const volatile uint32_t*>(Src); break;
    case 8: Value = *reinterpret_cast<const volatile uint64_t*>(Src); break;
    default: memcpy(&Value, reinterpret_cast<const void*>(Src), sizeof(Value)); break;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);

    if (Load.Vector) {
      FPRs[Reg] = Value;
    } else if (Reg != 31) {
      auto Result = static_cast<uint64_t>(Value);
      if (Load.Extend) {
        const int Shift = 64 - Load.Size * 8;
        Result = static_cast<uint64_t>(static_cast<int64_t>(Result << Shift) >> Shift);
        Result = Load.Extend == 4 ? static_cast<uint32_t>(Result) : Result;
      }
      GPRs[Reg] = Result;
    }
  }

  *PC += 4;
  return true;
}
} // namespace FEX::Windows::SharedDataPage
