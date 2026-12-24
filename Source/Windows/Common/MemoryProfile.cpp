// SPDX-License-Identifier: MIT
#include "MemoryProfile.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/fmt.h>

#include <cstdint>
#include <cstdlib>
#include <windows.h>
#include <winternl.h>

namespace FEX::Windows::MemoryProfile {
namespace {
constexpr uint64_t OwnersSize = 8ULL << 20;
constexpr uint64_t CountsSize = 16ULL << 20;
constexpr uint32_t MaxThreads = 127;

uint8_t* Base {};
uint32_t NextThread {};
bool Tried {};

void Open() {
  const char* Prefix = getenv("FEX_MEMORYPROFILE");
  if (!Prefix) {
    return;
  }
  const auto Path = fextl::fmt::format("{}-{}", Prefix, GetCurrentProcessId());
  HANDLE File = CreateFileA(Path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  if (File == INVALID_HANDLE_VALUE) {
    LogMan::Msg::EFmt("Memory profile: can't create {}", Path);
    return;
  }
  LARGE_INTEGER Size {.QuadPart = static_cast<LONGLONG>(OwnersSize + CountsSize * MaxThreads)};
  HANDLE Section {};
  NTSTATUS Status = NtCreateSection(&Section, SECTION_MAP_READ | SECTION_MAP_WRITE, nullptr, &Size, PAGE_READWRITE, SEC_COMMIT, File);
  void* Address {};
  SIZE_T ViewSize {};
  if (Status >= 0) {
    Status = NtMapViewOfSection(Section, GetCurrentProcess(), &Address, 0, 0, nullptr, &ViewSize, ViewUnmap, 0, PAGE_READWRITE);
  }
  if (Status < 0) {
    LogMan::Msg::EFmt("Memory profile: can't map {}: {:x}", Path, static_cast<uint32_t>(Status));
    return;
  }
  Base = static_cast<uint8_t*>(Address);
}
} // namespace

// The caller holds the thread creation lock.
void InitializeThread(FEXCore::Core::CpuStateFrame* Frame) {
  if (!Tried) {
    Tried = true;
    Open();
  }
  if (!Base) {
    return;
  }
  if (NextThread == MaxThreads) {
    LogMan::Msg::EFmt("Memory profile: thread left out, {} counted already", MaxThreads);
    return;
  }
  Frame->Pointers.ProfileCounts = reinterpret_cast<uint64_t>(Base + OwnersSize + CountsSize * NextThread);
  Frame->Pointers.ProfileThread = ++NextThread;
  Frame->Pointers.ProfileOwners = reinterpret_cast<uint64_t>(Base);
}
} // namespace FEX::Windows::MemoryProfile
