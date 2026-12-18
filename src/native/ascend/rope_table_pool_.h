#ifndef INFINI_OPS_ASCEND_ROPE_TABLE_POOL__H_
#define INFINI_OPS_ASCEND_ROPE_TABLE_POOL__H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "acl/acl.h"
#include "data_type_.h"
#include "error_.h"

namespace infini::ops::ascend {

// Process-level storage shared by all ascend `RotaryEmbedding` operator
// instances that expand the same packed `cos_sin_cache`.
//
// The ascend implementation expands the packed cache rows into two dense
// `[max_seq_len, head_size]` device tables. The tables depend only on the
// cache identity (address, shape, dtype, rotation layout), never on the
// token geometry of a request. The operator-instance cache in `operator.h`
// is keyed by tensor metadata and has no eviction, so the previous
// per-instance tables were rebuilt for every new prompt length and every
// layer, retaining roughly 0.3-0.8 GB per geometry until the process died
// (the long-run multi-request crash). Sharing the tables keeps the resident
// cost constant no matter how many token geometries a server sees.
//
// Handles are refcounted. When the last operator instance referencing a
// table pair is destroyed, the device memory is synchronised and released so
// in-process model reloads (which produce fresh cache tensors) do not
// accumulate either.

struct SharedRopeTables {
  void* cos{nullptr};
  void* sin{nullptr};
  size_t bytes{0};
  int64_t refs{0};
};

class RopeTablePool {
 public:
  struct Key {
    const void* source{nullptr};
    int64_t max_seq_len{0};
    int64_t head_size{0};
    int64_t rot_dim{0};
    int64_t element_size{0};
    // fp16 and bf16 share `element_size`, so the dtype must participate in
    // the identity: reusing an fp16 table for a bf16 instance that happens to
    // land on the same recycled cache address silently reinterprets the
    // table bits and corrupts the rotation.
    int64_t dtype{0};
    // Sampled content hash (head/middle/tail). Device allocators readily
    // recycle a freed cache tensor's address for the next test/model; the
    // pointer alone would then alias two different caches with identical
    // metadata. Hashing a few KiB at acquisition keeps the identity honest
    // at negligible cost (acquisition happens per operator instance, not
    // per call).
    uint64_t fingerprint{0};
    bool is_neox{false};

    bool operator==(const Key& o) const {
      return source == o.source && max_seq_len == o.max_seq_len &&
             head_size == o.head_size && rot_dim == o.rot_dim &&
             element_size == o.element_size && dtype == o.dtype &&
             fingerprint == o.fingerprint && is_neox == o.is_neox;
    }
  };

  struct KeyHash {
    size_t operator()(const Key& k) const {
      size_t h = std::hash<const void*>{}(k.source);
      h ^= std::hash<int64_t>{}(k.max_seq_len) + 0x9e3779b9 + (h << 6) +
           (h >> 2);
      h ^= std::hash<int64_t>{}(k.head_size) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.rot_dim) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.element_size) + 0x9e3779b9 + (h << 6) +
           (h >> 2);
      h ^= std::hash<int64_t>{}(k.dtype) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<uint64_t>{}(k.fingerprint) + 0x9e3779b9 + (h << 6) +
           (h >> 2);
      h ^= std::hash<bool>{}(k.is_neox) + 0x9e3779b9 + (h << 6) + (h >> 2);

      return h;
    }
  };

  static RopeTablePool& Get() {
    static RopeTablePool pool;

    return pool;
  }

  // Returns a handle whose reference count has been incremented. `fill` is
  // invoked exactly once per fresh table pair to materialise `(cos, sin)`.
  template <typename Fill>
  SharedRopeTables* Acquire(const Key& key, size_t bytes, Fill&& fill) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto& owned = entries_[key];

    if (!owned) {
      owned = std::make_unique<Entry>();
      auto ret =
          aclrtMalloc(&owned->tables.cos, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
      CheckAcl(ret, "RoPE shared cosine table allocation");
      ret = aclrtMalloc(&owned->tables.sin, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
      CheckAcl(ret, "RoPE shared sine table allocation");
      owned->tables.bytes = bytes;
      owned->key = key;
      fill(owned->tables.cos, owned->tables.sin);
    }

    owned->tables.refs += 1;

    return &owned->tables;
  }

  void Release(SharedRopeTables* tables) {
    if (tables == nullptr) return;

    std::lock_guard<std::mutex> lock(mutex_);

    assert(tables->refs > 0 && "RopeTablePool: unbalanced release");

    if (--tables->refs > 0) {
      return;
    }

    if (!IsAclRuntimeAlive()) {
      return;  // Leak once the CANN runtime is gone; freeing would crash.
    }

    int32_t device = -1;

    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
      return;
    }

    // Queued kernels may still read the tables; only release after the
    // device has drained. This runs when a model is torn down, not on the
    // hot path.
    if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
      return;
    }

    auto it = entries_.begin();

    while (it != entries_.end()) {
      if (&it->second->tables == tables) {
        if (tables->cos) aclrtFree(tables->cos);
        if (tables->sin) aclrtFree(tables->sin);
        entries_.erase(it);
        break;
      }
      ++it;
    }
  }

  ~RopeTablePool() {
    // The CANN runtime is usually finalised before static destructors run;
    // in that case the device allocations are already gone and touching
    // them would crash.
    int32_t device = -1;

    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
      return;
    }

    for (auto& [key, entry] : entries_) {
      if (entry->tables.cos) aclrtFree(entry->tables.cos);
      if (entry->tables.sin) aclrtFree(entry->tables.sin);
    }
  }

 private:
  struct Entry {
    SharedRopeTables tables;
    Key key;
  };

  std::mutex mutex_;

  std::unordered_map<Key, std::unique_ptr<Entry>, KeyHash> entries_;
};

}  // namespace infini::ops::ascend

#endif
