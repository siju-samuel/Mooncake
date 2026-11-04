// Copyright 2026 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Device-side synchronization shared by every Intel XPU Mooncake EP
// collective: how a rank addresses a peer's copy of the shared buffer, the
// ready-flag protocol (post, and poll with a timeout that drops a rank), the
// grid-wide arrival that stands in for SYCL's missing cooperative grid
// barrier, and the fences that make staged data visible across GPUs.

#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include "xpu_ep_common.h"

namespace mooncake {
namespace xpu_ep {

// Pointers into the current half are local addresses; a peer's copy is
// reached by rebasing onto peer_bases[rank].
struct PeerView {
    void* local_base;
    void* const* peer_bases;  // device table, nullptr for an unmapped rank
};

using vec4 = sycl::vec<uint32_t, 4>;

template <typename T>
using device_atomic =
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>;

// The address `local` has in rank `rank`'s copy of the shared buffer, or null
// when that rank is not mapped here.
XPU_EP_INLINE uint8_t* rebase(const PeerView& pv, const void* local, int rank) {
    void* b = pv.peer_bases[rank];
    if (!b) return nullptr;
    return static_cast<uint8_t*>(b) +
           (static_cast<const uint8_t*>(local) -
            static_cast<const uint8_t*>(pv.local_base));
}

// A remote load takes a PCIe round trip, so a work-item issues this many
// independent loads before it uses any of them.
constexpr int kPullUnroll = 8;

// A poll iteration takes a few thousand cycles; anything longer between two
// clock reads is the thread having been preempted and resumed.
constexpr uint64_t kMaxClockStep = 1ull << 20;

// How long a poll loop has been waiting. The cycle counter is per execution
// unit, so a thread resumed on another one sees it jump in either direction;
// summing only short steps keeps such a jump from firing the timeout.
class WaitTimer {
   public:
    explicit WaitTimer(int64_t timeout_ticks)
        : ticks_(timeout_ticks), prev_(device_clock()) {}

    // True once more than the timeout has passed. Always false when the
    // caller asked for no timeout.
    XPU_EP_INLINE bool expired() {
        if (ticks_ < 0) return false;
        const uint64_t now = device_clock();
        const uint64_t step = now - prev_;
        if (step < kMaxClockStep) waited_ += step;
        prev_ = now;
        return waited_ > static_cast<uint64_t>(ticks_);
    }

   private:
    int64_t ticks_;
    uint64_t prev_;
    uint64_t waited_ = 0;
};

// Spins until *flag is non-zero. Returns 0 when `src_rank` is (or becomes,
// after timeout_ticks) inactive, matching the CUDA receive loop.
XPU_EP_INLINE int wait_flag(const int* flag, int32_t* active_ranks,
                            int src_rank, int64_t timeout_ticks) {
    device_atomic<int32_t> active(active_ranks[src_rank]);
    WaitTimer timer(timeout_ticks);
    int v;
    while ((v = uc_load(flag)) == 0) {
        if (timer.expired()) active.store(0);
        if (active.load() == 0) return 0;
    }
    return v;
}

// Spins until *flag has reached round `want`. Rounds only ever grow, so the
// test is on the signed difference and survives the counter wrapping. Returns
// false when `src_rank` is (or becomes, after timeout_ticks) inactive.
XPU_EP_INLINE bool wait_round(const int* flag, int32_t* active_ranks,
                              int src_rank, int32_t want,
                              int64_t timeout_ticks) {
    device_atomic<int32_t> active(active_ranks[src_rank]);
    WaitTimer timer(timeout_ticks);
    while (static_cast<int32_t>(static_cast<uint32_t>(uc_load(flag)) -
                                static_cast<uint32_t>(want)) < 0) {
        if (timer.expired()) active.store(0);
        if (active.load() == 0) return false;
    }
    return true;
}

// Every work-group calls this once at the end of a send kernel. Returns true
// in exactly one work-group -- the last to arrive -- once every other
// work-group's staging stores have been made visible system-wide.
XPU_EP_INLINE bool arrive_last(sycl::nd_item<1> it, int* done_counter,
                               int* is_last) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    sycl::group_barrier(it.get_group());
    if (it.get_local_id(0) == 0) {
        sycl::atomic_ref<int, sycl::memory_order::acq_rel,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            done(*done_counter);
        const int prev = done.fetch_add(1);
        const bool last = prev == static_cast<int>(it.get_group_range(0)) - 1;
        if (last) done.store(0);
        *is_last = last;
    }
    sycl::group_barrier(it.get_group());
    if (!*is_last) return false;
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return true;
}

// Tells every rank that this one's staging is ready, by setting
// flags[this rank] in that rank's copy of the shared region. The value is
// `base`, or with `values`, values[r] + base for rank r, which saves the
// receiver a remote read. Called by `stride` work-items of one work-group.
XPU_EP_INLINE void post_ready(int tid, int stride, const PeerView& pv,
                              int* flags, int rank, int num_ranks, int base,
                              const int* values = nullptr) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    for (int r = tid; r < num_ranks; r += stride) {
        int* flag =
            reinterpret_cast<int*>(rebase(pv, flags + rank * kReadyStride, r));
        if (flag) uc_store(flag, values ? values[r] + base : base);
    }
}

// A system-scope acquire invalidates the caches this work-group reads
// through (its Xe-core's L1 and the shared L3), so the leader issuing it
// before a barrier covers every work-item -- not one per work-item, which at
// 512 lanes per work-group dominates a decode-sized receive.
XPU_EP_INLINE void group_acquire(sycl::nd_item<1> it) {
    sycl::group_barrier(it.get_group());
    if (it.get_local_id(0) == 0)
        sycl::atomic_fence(sycl::memory_order::acquire,
                           sycl::memory_scope::system);
    sycl::group_barrier(it.get_group());
}

}  // namespace xpu_ep
}  // namespace mooncake
