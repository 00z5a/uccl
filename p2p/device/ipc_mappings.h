#pragma once

#include "util/debug.h"
#include "util/gpu_rt.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>

namespace uccl::device {

// Importing an IPC handle maps the peer's allocation, which costs far more than
// a small copy. This keeps idle mappings, up to a limit, so that the next
// operation on the same allocation can reuse them. Memory the peer frees is
// only returned to its GPU once it is unmapped here.
class IpcMappingCache {
 public:
  explicit IpcMappingCache(size_t limit = default_limit()) : limit_(limit) {}
  ~IpcMappingCache() {
    // The runtime may already be unloaded at process exit.
    int dev = 0;
    if (!entries_.empty() && gpuGetDevice(&dev) == gpuSuccess) trim(0);
  }
  IpcMappingCache(IpcMappingCache const&) = delete;
  IpcMappingCache& operator=(IpcMappingCache const&) = delete;

  // Map `handle` on the current device. Pair every open() with a close().
  void* open(gpuIpcMemHandle_t const& handle, uint64_t conn_id) {
    int dev = 0;
    GPU_RT_CHECK(gpuGetDevice(&dev));
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->dev != dev ||
          std::memcmp(&it->handle, &handle, sizeof(handle)) != 0)
        continue;
      ++it->users;
      it->conn_id = conn_id;
      it->dropped = false;
      entries_.splice(entries_.begin(), entries_, it);
      return it->ptr;
    }
    void* ptr = nullptr;
    auto rc = gpuIpcOpenMemHandle(&ptr, handle, gpuIpcMemLazyEnablePeerAccess);
    if (rc != gpuSuccess) {
      // A kept mapping is in the way if the peer reused a freed address.
      trim(0);
      rc = gpuIpcOpenMemHandle(&ptr, handle, gpuIpcMemLazyEnablePeerAccess);
    }
    GPU_RT_CHECK(rc);
    entries_.push_front({handle, dev, ptr, conn_id, 1, false});
    trim(limit_);
    return ptr;
  }

  void close(void* ptr) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.begin();
    while (it != entries_.end() && (it->ptr != ptr || it->users == 0)) ++it;
    UCCL_CHECK(it != entries_.end()) << "IPC mapping is not open";
    if (--it->users == 0 && (it->dropped || entries_.size() > limit_))
      unmap(it);
  }

  // Forget the mappings `conn_id` used last: idle ones now, busy ones when
  // their last operation closes them.
  void drop(uint64_t conn_id) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (it->conn_id != conn_id) {
        ++it;
      } else if (it->users != 0) {
        it->dropped = true;
        ++it;
      } else {
        it = unmap(it);
      }
    }
  }

 private:
  struct Entry {
    gpuIpcMemHandle_t handle;
    int dev;
    void* ptr;
    uint64_t conn_id;
    size_t users;
    bool dropped;
  };
  using Iter = std::list<Entry>::iterator;

  static size_t default_limit() {
    if (Backend::ipc_mapping_cache_size == 0) return 0;
    char const* env = std::getenv("UCCL_P2P_IPC_CACHE_SIZE");
    return env ? std::strtoul(env, nullptr, 10)
               : Backend::ipc_mapping_cache_size;
  }

  // Unmap the least recently used idle entries until at most `limit` are left.
  void trim(size_t limit) {
    for (auto it = entries_.end();
         it != entries_.begin() && entries_.size() > limit;) {
      --it;
      if (it->users == 0) it = unmap(it);
    }
  }

  Iter unmap(Iter it) {
    int dev = 0;
    GPU_RT_CHECK(gpuGetDevice(&dev));
    GPU_RT_CHECK(gpuSetDevice(it->dev));
    GPU_RT_CHECK(gpuIpcCloseMemHandle(it->ptr));
    GPU_RT_CHECK(gpuSetDevice(dev));
    return entries_.erase(it);
  }

  size_t const limit_;
  std::mutex mu_;
  std::list<Entry> entries_;  // most recently used first
};

}  // namespace uccl::device
