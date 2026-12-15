"""Compile real runtime adapters against narrow, non-SDK contract doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
enum Error { success = 0, invalid = 1, unknown = 2 };
struct Handle { char reserved[64]{}; };
struct Attributes {
  int type = 2;
  int device = 3;
  void* deviceBasePointer = reinterpret_cast<void*>(0x12341000);
  size_t size = 4096;
};
inline Attributes attributes;
inline Error pointer_error = success, export_error = success;
inline int export_calls = 0;
inline void* export_base = nullptr;
inline Error get_attributes(Attributes* out, void const*) {
  if (pointer_error == success) *out = attributes;
  return pointer_error;
}
inline Error export_handle(Handle* out, void* base) {
  ++export_calls;
  export_base = base;
  if (export_error == success) out->reserved[0] = export_calls;
  return export_error;
}
inline Error driver_range(uintptr_t* base, size_t* size, uintptr_t) {
  *base = reinterpret_cast<uintptr_t>(attributes.deviceBasePointer);
  *size = attributes.size;
  return success;
}
inline Error runtime_range(void** base, size_t* size, void*) {
  *base = attributes.deviceBasePointer;
  *size = attributes.size;
  return success;
}
inline Error unused_api(...) { return success; }
inline int copy_calls = 0, peer_calls = 0, last_dst_device = -1, last_src_device = -1;
inline void* last_dst = nullptr;
inline void const* last_src = nullptr;
inline size_t last_size = 0;
inline void* last_stream = nullptr;
inline int last_kind = -1;
inline Error copy_error = success;
inline Error copy(void* dst, void const* src, size_t size, int kind, void* stream) {
  ++copy_calls; last_dst = dst; last_src = src; last_size = size;
  last_kind = kind; last_stream = stream; return copy_error;
}
inline Error cnrt_copy(void* dst, void* src, size_t size, void* stream, int kind) {
  return copy(dst, src, size, kind, stream);
}
inline Error peer_copy(void* dst, int dst_device, void const* src,
                       int src_device, size_t size, void* stream) {
  ++peer_calls; last_dst = dst; last_src = src; last_size = size;
  last_dst_device = dst_device; last_src_device = src_device;
  last_stream = stream; return copy_error;
}
// Ordinals 0-3 and 4-5 are two peer groups without access to each other.
inline int device_count = 6, peer_queries = 0, last_error_calls = 0;
inline Error get_device_count(int* count) { *count = device_count; return success; }
inline bool peer_pair(int device, int peer) { return (device < 4) == (peer < 4); }
inline Error can_access_peer(int* can, int device, int peer) {
  ++peer_queries; *can = peer_pair(device, peer); return success;
}
inline Error cnrt_device_count(unsigned* count) { *count = device_count; return success; }
inline Error cnrt_peer_accessibility(unsigned* can, int device, int peer) {
  ++peer_queries; *can = peer_pair(device, peer); return success;
}
inline Error get_last_error() { ++last_error_calls; return success; }
// Imports: each open maps at a new address; closing needs the same device.
struct Mapped { void* ptr; int device; char allocation; };
inline std::vector<Mapped> mapped;
inline int device = 0, opens = 0, blocked_by = -1;
inline Error device_error = success;
inline Error get_device(int* out) {
  if (device_error == success) *out = device;
  return device_error;
}
inline Error set_device(int value) { device = value; return success; }
inline Error open_handle(void** ptr, Handle handle, unsigned) {
  for (auto& m : mapped)
    if (m.allocation == blocked_by) return unknown;
  *ptr = reinterpret_cast<void*>(uintptr_t(++opens) << 12);
  mapped.push_back({*ptr, device, handle.reserved[0]});
  return success;
}
inline Error close_handle(void* ptr) {
  for (auto it = mapped.begin(); it != mapped.end(); ++it) {
    if (it->ptr != ptr) continue;
    if (it->device != device) return invalid;
    mapped.erase(it);
    return success;
  }
  return invalid;
}
inline char const* error_string(Error) { return "fake error"; }
"""

CHECKS = r"""
#include <cassert>
#include "util/gpu_rt.h"
#include "device/ipc.h"
#include "device/ipc_mappings.h"
#include "util/nccl_types.h"
bool is_mapped(char allocation) {
  for (auto& m : mapped)
    if (m.allocation == allocation) return true;
  return false;
}
void check_mapping_cache() {
  using uccl::device::IpcMappingCache;
  auto handle = [](char allocation) {
    gpuIpcMemHandle_t h{};
    h.reserved[0] = allocation;
    return h;
  };
  {
    IpcMappingCache cache(2);
    auto use = [&](char allocation, uint64_t conn) {
      void* ptr = cache.open(handle(allocation), conn);
      cache.close(ptr);
      return ptr;
    };
    void* first = use(1, 7);
    assert(use(1, 7) == first && opens == 1);
    // The least recently used mapping goes first, on the device it was made on.
    device = 3;
    use(2, 8);
    use(1, 7);  // another device needs its own mapping and evicts the older one
    assert(opens == 3 && mapped.size() == 2 && device == 3);
    use(2, 8);
    use(3, 8);
    assert(opens == 4 && is_mapped(2) && is_mapped(3) && !is_mapped(1));
    // Busy mappings stay, and the limit holds again once they are closed.
    void* busy[4];
    for (int i = 0; i < 4; ++i) busy[i] = cache.open(handle(10 + i), 8);
    assert(mapped.size() == 4);
    for (void* ptr : busy) cache.close(ptr);
    assert(mapped.size() == 2);
    // Dropping a connection unmaps its idle entries now, busy ones on close.
    use(20, 7);
    void* inflight = cache.open(handle(21), 8);
    cache.drop(8);
    assert(is_mapped(20) && is_mapped(21) && mapped.size() == 2);
    cache.close(inflight);
    assert(is_mapped(20) && mapped.size() == 1);
    // Another connection that picks up a dropped busy mapping keeps it.
    inflight = cache.open(handle(20), 8);
    cache.drop(8);
    use(20, 7);
    cache.close(inflight);
    assert(is_mapped(20) && mapped.size() == 1);
    // An idle mapping that blocks a new one is unmapped and the open retried.
    blocked_by = 20;
    use(22, 7);
    blocked_by = -1;
    assert(is_mapped(22) && mapped.size() == 1);
  }
  assert(mapped.empty());
  {
    // The runtime can be gone when a static endpoint is destroyed.
    IpcMappingCache cache(2);
    cache.close(cache.open(handle(1), 7));
    device_error = unknown;
  }
  device_error = success;
  mapped.clear();
  {
    IpcMappingCache cache;
    cache.close(cache.open(handle(1), 7));
#if defined(USE_CUDA)
    assert(mapped.size() == 1);
#else
    assert(mapped.empty());
#endif
  }
  assert(mapped.empty());
  setenv("UCCL_P2P_IPC_CACHE_SIZE", "0", 1);
  IpcMappingCache off;
  off.close(off.open(handle(1), 7));
  assert(mapped.empty());
}
int main() {
  check_mapping_cache();
  using NcclSend = ncclResult_t (*)(void const*, size_t, ncclDataType_t, int, ncclComm_t, gpuStream_t);
  static_assert(std::is_same_v<decltype(&ncclSend), NcclSend>);
  GpuIpcExportContext context;
  GpuIpcExport out;
  void* ptr = reinterpret_cast<void*>(0x12341234);
  assert(gpuExportIpcRange(&context, ptr, 64, &out) == gpuSuccess);
  assert(out.offset == 0x234);
  assert(export_base == attributes.deviceBasePointer);
#if defined(__CAMBRICON_PLATFORM_MLU__)
  assert(out.owner_device == 3);
  assert(gpuExportIpcRange(&context, ptr, 64, &out) == gpuSuccess);
  assert(export_calls == 1);
  GpuIpcExportContext other;
  assert(gpuExportIpcRange(&other, ptr, 64, &out) == gpuSuccess);
  assert(export_calls == 2);
  attributes.device = 4;
  assert(gpuExportIpcRange(&context, ptr, 64, &out) == gpuSuccess);
  assert(export_calls == 3 && out.owner_device == 4);
#else
  assert(out.owner_device == -1);
  assert(gpuExportIpcRange(&context, ptr, 64, &out) == gpuSuccess);
  assert(export_calls == 2);
#endif
  int calls = export_calls;
  out.offset = 99;
  out.owner_device = 42;
  out.handle.reserved[0] = 7;
  assert(gpuExportIpcRange(&context, ptr, 4096, &out) != gpuSuccess);
  assert(gpuExportIpcRange(&context, ptr, SIZE_MAX, &out) != gpuSuccess);
  assert(gpuExportIpcRange(nullptr, ptr, 64, &out) != gpuSuccess);
  assert(gpuExportIpcRange(&context, nullptr, 64, &out) != gpuSuccess);
  assert(gpuExportIpcRange(&context, ptr, 64, nullptr) != gpuSuccess);
  assert(export_calls == calls);
  assert(out.offset == 99 && out.owner_device == 42 && out.handle.reserved[0] == 7);
  GpuIpcExportContext fresh;
  export_error = unknown;
  assert(gpuExportIpcRange(&fresh, ptr, 64, &out) == unknown);
  assert(out.offset == 99 && out.owner_device == 42 && out.handle.reserved[0] == 7);
  using namespace uccl::device;
  assert(ipc_open_device(0, -1) == 0);
  assert(ipc_open_device(0, 3) == (Backend::ipc_owner_context ? 3 : 0));
  // Cross-process exporter ordinals are not local CUDA/HIP ordinals.
#if defined(__CAMBRICON_PLATFORM_MLU__)
  assert(ipc_async_device(0, 3, false) == 3);
#else
  assert(ipc_async_device(0, 3, false) == 0);
#endif
  // Same-process direct addresses still use the allocation owner's context.
  assert(ipc_async_device(0, 3, true) == 3);
  assert(ipc_async_device(2, -1, false) == 2);
  assert(ipc_async_device(2, -1, true) == 2);
  auto* dst = reinterpret_cast<void*>(0x5000);
  auto* src = reinterpret_cast<void*>(0x7000);
  auto* stream = reinterpret_cast<void*>(0x9000);
  assert(ipc_copy_async(dst, 3, src, 0, 128, false, 2, stream) == success);
  assert(peer_calls == int(Backend::ipc_owner_context));
  assert(copy_calls == int(!Backend::ipc_owner_context));
  assert(last_dst == dst && last_src == src && last_size == 128 && last_stream == stream);
  if (Backend::ipc_owner_context) assert(last_dst_device == 3 && last_src_device == 0);
  assert(ipc_copy_async(dst, 0, src, 3, 128, false, 2, stream) == success);
  if (Backend::ipc_owner_context) assert(last_dst_device == 0 && last_src_device == 3);
  int peers = peer_calls;
  // Host and same-device transfers must always use the regular copy API.
  assert(ipc_copy_async(dst, 3, src, 0, 128, true, 1, stream) == success);
  assert(last_kind == 1 && peer_calls == peers);
  assert(ipc_copy_async(dst, 0, src, 0, 128, false, 2, stream) == success);
  assert(last_kind == 2 && peer_calls == peers);
  copy_error = unknown;
  assert(ipc_copy_async(dst, 3, src, 0, 128, false, 2, stream) == unknown);
  copy_error = success;
  // Without peer access every runtime opens and copies in the owner's context.
  assert(ipc_open_device(0, 5) == 5);
  assert(ipc_async_device(0, 5, false) == 5);
  peers = peer_calls;
  int copies = copy_calls;
  assert(ipc_copy_async(dst, 5, src, 0, 128, false, 2, stream) == success);
  assert(peer_calls == peers + 1 && copy_calls == copies);
  assert(last_dst_device == 5 && last_src_device == 0);
  assert(ipc_copy_async(dst, 0, src, 5, 128, false, 2, stream) == success);
  assert(peer_calls == peers + 2 && last_dst_device == 0 && last_src_device == 5);
  assert(ipc_copy_async(dst, 5, src, 0, 128, true, 1, stream) == success);
  assert(last_kind == 1 && peer_calls == peers + 2 && copy_calls == copies + 1);
  // Owner-context runtimes never need the query.
  if (Backend::ipc_owner_context) assert(peer_queries == 0);
  assert(peer_accessible(0, 3) && peer_accessible(3, 0) && peer_accessible(4, 5));
  assert(!peer_accessible(0, 5) && !peer_accessible(5, 0));
  // Each pair is queried once and the runtime error state is cleared.
  int queries = peer_queries;
  assert(last_error_calls == queries);
  assert(!peer_accessible(0, 5) && peer_accessible(0, 3));
  assert(peer_queries == queries);
  // Unknown, invisible or identical ordinals keep the previous behavior.
  assert(peer_accessible(0, -1) && peer_accessible(-1, 0) && peer_accessible(2, 2));
  assert(peer_accessible(0, 6) && peer_accessible(6, 0));
  assert(peer_queries == queries);
  assert(ipc_open_device(0, 6) == (Backend::ipc_owner_context ? 6 : 0));
}
"""


def runtime_header(backend):
    if backend == "cnrt":
        aliases = {
            "cnrtRet_t": "Error",
            "cnrtSuccess": "success",
            "cnrtErrorArgsInvalid": "invalid",
            "cnrtIpcMemHandle": "Handle",
            "cnrtPointerAttributes_t": "Attributes",
            "cnrtPointerGetAttributes": "get_attributes",
            "cnrtAcquireMemHandle": "export_handle",
            "cnrtMemTypeDevice": "2",
            "cnrtQueue_t": "void*",
            "cnrtNotifier_t": "void*",
            "cnrtMemTransDir_t": "int",
            "CNresult": "Error",
            "CNaddr": "uintptr_t",
        }
        for function in (
            "cnrtQueueCreate",
            "cnrtNotifierCreate",
            "cnrtQueueWaitNotifier",
        ):
            aliases[function] = "unused_api"
        aliases.update(
            {
                "cnrtGetDeviceCount": "cnrt_device_count",
                "cnrtGetPeerAccessibility": "cnrt_peer_accessibility",
            }
        )
    else:
        aliases = {
            f"{backend}Error_t": "Error",
            f"{backend}Success": "success",
            f"{backend}ErrorInvalidValue": "invalid",
            f"{backend}IpcMemHandle_t": "Handle",
            f"{backend}PointerAttributes": "Attributes",
            f"{backend}PointerAttribute_t": "Attributes",
            f"{backend}PointerGetAttributes": "get_attributes",
            f"{backend}IpcGetMemHandle": "export_handle",
            f"{backend}MemGetAddressRange": "runtime_range",
            f"{backend}MemoryTypeDevice": "2",
            f"{backend}MemoryTypeManaged": "3",
            f"{backend}Deviceptr_t": "uintptr_t",
            f"{backend}MemRangeHandleType": "int",
            "CUresult": "Error",
            "CUdeviceptr": "uintptr_t",
            "CUmemRangeHandleType": "int",
            "CUDA_SUCCESS": "success",
            "cuMemGetAddressRange": "driver_range",
            f"{backend}GetDeviceCount": "get_device_count",
            f"{backend}DeviceCanAccessPeer": "can_access_peer",
        }
    aliases.update(
        {
            f"{backend}Stream_t": "void*",
            f"{backend}MemcpyAsync": "cnrt_copy" if backend == "cnrt" else "copy",
            f"{backend}MemcpyPeerAsync": "peer_copy",
            f"{backend}GetLastError": "get_last_error",
            f"{backend}GetDevice": "get_device",
            f"{backend}SetDevice": "set_device",
            f"{backend}{'MapMemHandle' if backend == 'cnrt' else 'IpcOpenMemHandle'}": "open_handle",
            f"{backend}{'UnMapMemHandle' if backend == 'cnrt' else 'IpcCloseMemHandle'}": "close_handle",
            f"{backend}IpcMemLazyEnablePeerAccess": "0",
            f"{backend}{'GetErrorStr' if backend == 'cnrt' else 'GetErrorString'}": "error_string",
        }
    )
    return '#include "runtime.h"\n' + "\n".join(
        f"#define {name} {value}" for name, value in aliases.items()
    )


class GpuIpcExportTests(unittest.TestCase):
    def test_cuda_hip_cnrt_export_contract(self):
        compiler = os.environ.get("CXX", "c++")
        self.assertIsNotNone(shutil.which(compiler))
        for backend, macro, headers in (
            ("cuda", "USE_CUDA", ("cuda.h", "cuda_runtime.h")),
            (
                "hip",
                "__HIP_PLATFORM_AMD__",
                ("hip/hip_runtime.h", "hip/hip_runtime_api.h"),
            ),
            ("cnrt", "__CAMBRICON_PLATFORM_MLU__", ("cn_api.h", "cnrt.h")),
        ):
            with (
                self.subTest(backend=backend),
                tempfile.TemporaryDirectory() as directory,
            ):
                directory = Path(directory)
                (directory / "runtime.h").write_text(RUNTIME)
                for header in headers:
                    path = directory / header
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(runtime_header(backend))
                exe = str(directory / "test")
                result = subprocess.run(
                    [
                        compiler,
                        "-std=c++17",
                        "-pthread",
                        f"-D{macro}",
                        "-I",
                        str(directory),
                        "-I",
                        str(ROOT / "include"),
                        "-I",
                        str(ROOT / "p2p"),
                        "-x",
                        "c++",
                        "-",
                        "-o",
                        exe,
                    ],
                    input=CHECKS,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                result = subprocess.run(
                    [exe], capture_output=True, text=True, timeout=10
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
