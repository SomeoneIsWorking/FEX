// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/TypeDefines.h>
#include "Windows/Common/FEXUnixLib.h"

#include <array>
#include <chrono>
#include <libloaderapi.h>
#include <sysinfoapi.h>
#include <synchapi.h>
#include <windef.h>
#include <winternl.h>
#include <winnt.h>
#include <wine/debug.h>

namespace FEX::Windows::Allocator {
void SetupHooks(HMODULE ntdll) {
  FEXCore::Allocator::HookPtrs Ptrs {};

  Ptrs = {
    .VirtualName = UnixLib::VirtualName,
    .VirtualTHPControl = UnixLib::VirtualTHPControl,
  };

  SYSTEM_INFO system_info {};
  GetSystemInfo(&system_info);
  FEXCore::Allocator::SetupHooks(system_info.dwPageSize, Ptrs);
}

// Wine extension to MemExtendedParameterAttributeFlags (see Wine's winternl.h): on hosts that refuse
// RWX mappings, back the allocation with per-thread W^X JIT memory (MAP_JIT on macOS) instead of
// flipping page protections on faults. Every write must be inside a FEXCore::Allocator::ScopedJITWrite.
constexpr ULONG MEM_EXTENDED_PARAMETER_WINE_UNIX_JIT = 0x80000000;

// Calls ntdll directly: CommonWindows is also linked into FEXOfflineCompiler, an ordinary executable
// without the modules' VirtualAlloc2, and kernel32 doesn't export it.
static void* AllocateJIT(size_t Size) {
  MEM_EXTENDED_PARAMETER Parameters[2] {};
  ULONG Count = 1;
  Parameters[0].Type = MemExtendedParameterAttributeFlags;
  Parameters[0].ULong64 = MEM_EXTENDED_PARAMETER_WINE_UNIX_JIT;
#ifdef ARCHITECTURE_arm64ec
  Parameters[0].ULong64 |= MEM_EXTENDED_PARAMETER_EC_CODE;
#else
  // Keep the code above the emulated 32-bit address space, as the WOW64 module's VirtualAlloc2 does.
  SYSTEM_BASIC_INFORMATION Info;
  MEM_ADDRESS_REQUIREMENTS Requirements {};
  if (!NtQuerySystemInformation(SystemEmulationBasicInformation, &Info, sizeof(Info), nullptr)) {
    Requirements.LowestStartingAddress = reinterpret_cast<void*>(Info.HighestUserAddress & ~(Info.AllocationGranularity - 1));
    Parameters[1].Type = MemExtendedParameterAddressRequirements;
    Parameters[1].Pointer = &Requirements;
    Count = 2;
  }
#endif
  void* Ptr = nullptr;
  SIZE_T AllocSize = Size;
  if (NtAllocateVirtualMemoryEx(NtCurrentProcess(), &Ptr, &AllocSize, MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN, PAGE_EXECUTE_READWRITE,
                                Parameters, Count)) {
    return nullptr;
  }
  return Ptr;
}

void EnableJITWriteProtect() {
  FEXCore::Allocator::SetJITHooks(UnixLib::JITWriteProtect, AllocateJIT);
}
} // namespace FEX::Windows::Allocator
