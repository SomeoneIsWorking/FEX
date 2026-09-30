// SPDX-License-Identifier: MIT
#pragma once
#include <winternl.h>

namespace FEX::Windows::Allocator {
void SetupHooks(HMODULE ntdll);

// Backs JIT code buffers with per-thread W^X memory; the host must support it (see UnixLib).
void EnableJITWriteProtect();
}
