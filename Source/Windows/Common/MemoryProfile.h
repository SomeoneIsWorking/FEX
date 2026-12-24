// SPDX-License-Identifier: MIT
#pragma once

// Counts which thread touches which 64 KB of memory, to judge what ordering memory per owner would save.
// FEX_MEMORYPROFILE=<path prefix> makes a file <prefix>-<process id>, written while the program runs:
//   8 MB:  1M x { u32 last thread, u32 changes of thread }, indexed by address bits 16-35
//   then 16 MB per thread (up to 127): 1M x { u64 ordered loads, u64 ordered stores }
namespace FEXCore::Core {
struct CpuStateFrame;
}

namespace FEX::Windows::MemoryProfile {
void InitializeThread(FEXCore::Core::CpuStateFrame* Frame);
}
