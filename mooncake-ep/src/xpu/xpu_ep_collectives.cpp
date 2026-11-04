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

// SYCL barrier and all-reduce for the Intel XPU Mooncake EP group. Both are
// pulled like dispatch and combine: a rank stages its contribution in its own
// buffer and writes only a round number to its peers, which then read that
// staging over PCIe (or Xe Link). Writing to several peers at once is an
// order of magnitude slower than reading from them, so peer writes stay down
// to the flags.
//
// All-reduce is a direct reduction rather than a ring: every rank reads every
// other rank's contribution once and reduces it locally. At the sizes EP
// reduces -- routing statistics, auxiliary losses, a few thousand expert
// counts -- a ring's extra round trips cost more than the bytes it saves, and
// a direct reduction is one round of two kernels whatever the rank count.
// A rank here reads (ranks - 1) times the payload against a ring's ~2,
// though, so once a reduction is large enough for bandwidth rather than
// latency to decide, torch.distributed wins (see Buffer.all_reduce).
// Every rank reduces in rank order, so all ranks produce the same bits.

#include "xpu_ep_collectives.h"

#include <algorithm>

#include "xpu_ep_common.h"
#include "xpu_ep_sync.h"

namespace mooncake {
namespace xpu_ep {

namespace {

// Smaller than the dispatch and combine work-groups: a reduction is bound by
// how many peer reads are in flight, which more work-groups serve better than
// wider ones.
constexpr int kCollWGSize = 256;

// How an element is stored and what it is reduced in. BF16 and FP16
// accumulate in float and round once at the end, as the combine kernels do,
// rather than rounding after every rank.
struct ElemF32 {
    using Store = float;
    using Acc = float;
    static XPU_EP_INLINE Acc load(Store s) { return s; }
    static XPU_EP_INLINE Store save(Acc a) { return a; }
};

struct ElemBF16 {
    using Store = uint16_t;
    using Acc = float;
    static XPU_EP_INLINE Acc load(Store s) { return bf16_bits_to_float(s); }
    static XPU_EP_INLINE Store save(Acc a) { return float_to_bf16_bits(a); }
};

struct ElemF16 {
    using Store = sycl::half;
    using Acc = float;
    static XPU_EP_INLINE Acc load(Store s) { return static_cast<float>(s); }
    static XPU_EP_INLINE Store save(Acc a) {
        return static_cast<sycl::half>(a);
    }
};

struct ElemI32 {
    using Store = int32_t;
    using Acc = int32_t;
    static XPU_EP_INLINE Acc load(Store s) { return s; }
    static XPU_EP_INLINE Store save(Acc a) { return a; }
};

struct ElemI64 {
    using Store = int64_t;
    using Acc = int64_t;
    static XPU_EP_INLINE Acc load(Store s) { return s; }
    static XPU_EP_INLINE Store save(Acc a) { return a; }
};

// The reduction is a kernel argument rather than a template parameter: it is
// the same for every work-item, so the branch costs nothing next to the peer
// read that feeds it, and the device code stays one kernel per element type
// instead of one per (type, reduction) pair.
template <typename A>
XPU_EP_INLINE A apply_op(CollectiveOp op, A a, A b) {
    switch (op) {
        case CollectiveOp::kMax:
            return a > b ? a : b;
        case CollectiveOp::kMin:
            return a < b ? a : b;
        default:
            return a + b;
    }
}

// Work-groups for `work` items of this round, capped so a long reduction
// loops inside the kernel instead of launching unboundedly many groups.
int work_groups(int64_t work, int max_wgs) {
    const int64_t want =
        (std::max<int64_t>(work, 1) + kCollWGSize - 1) / kCollWGSize;
    return static_cast<int>(
        std::min<int64_t>(std::max<int64_t>(want, 1), std::max(max_wgs, 1)));
}

// Fills s_src[r] with the address of rank r's staging in this process, or 0
// for a rank this reduction leaves out: one that is not mapped, or that a
// wait has just dropped from active_ranks. This rank is never left out -- it
// is never inactive to itself -- so the reduction always has a contribution.
XPU_EP_INLINE void resolve_sources(sycl::nd_item<1> it, const CollectiveArgs& a,
                                   uint64_t* s_src) {
    const int tid = static_cast<int>(it.get_local_id(0));
    for (int r = tid; r < a.num_ranks; r += kCollWGSize) {
        uint8_t* p = rebase(a.peers, a.stage, r);
        const bool live =
            p != nullptr &&
            (r == a.rank ||
             device_atomic<int32_t>(a.active_ranks[r]).load() != 0);
        s_src[r] = live ? reinterpret_cast<uint64_t>(p) : 0;
    }
    sycl::group_barrier(it.get_group());
}

template <typename E>
sycl::event all_reduce_recv_impl(sycl::queue& q, const CollectiveArgs a) {
    using Store = typename E::Store;
    using Acc = typename E::Acc;
    // Peer reads go 16 bytes at a time; only a last partial vector is read
    // element by element.
    constexpr int kPer = static_cast<int>(sizeof(vec4) / sizeof(Store));
    const int64_t nvec = a.num_elements / kPer;
    const int num_wgs = work_groups(nvec, a.max_wgs);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> s_src(std::max(a.num_ranks, 1), h);
        sycl::local_accessor<int, 1> s_last(1, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kCollWGSize,
                              kCollWGSize),
            [=](sycl::nd_item<1> it) {
                const int tid = static_cast<int>(it.get_local_id(0));
                const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
                const int64_t gstride =
                    static_cast<int64_t>(num_wgs) * kCollWGSize;

                // Wait for every rank's staging. One that does not arrive in
                // time is dropped from active_ranks and left out of the
                // reduction, as a timed-out rank is in dispatch and combine.
                for (int r = tid; r < a.num_ranks; r += kCollWGSize)
                    if (a.peers.peer_bases[r])
                        wait_round(a.arrive + r * kReadyStride, a.active_ranks,
                                   r, a.round, a.timeout_ticks);
                group_acquire(it);
                resolve_sources(it, a, &s_src[0]);

                // A work-item reads its vector from every rank before it
                // reduces any of them, as coop_pull does with its unrolled
                // loads: a peer read is a PCIe round trip, and one in flight
                // at a time would leave the link idle for most of it.
                // Lane-adjacent work-items read adjacent vectors, so each
                // load is one coalesced burst per sub-group.
                for (int64_t vi = gid; vi < nvec; vi += gstride) {
                    Acc acc[kPer];
                    bool have = false;
                    for (int r0 = 0; r0 < a.num_ranks; r0 += kPullUnroll) {
                        uint64_t src[kPullUnroll];
                        vec4 v[kPullUnroll];
#pragma unroll
                        for (int u = 0; u < kPullUnroll; ++u) {
                            const int r = r0 + u;
                            src[u] = r < a.num_ranks ? s_src[r] : 0;
                            v[u] =
                                src[u]
                                    ? reinterpret_cast<const vec4*>(src[u])[vi]
                                    : vec4(0);
                        }
#pragma unroll
                        for (int u = 0; u < kPullUnroll; ++u) {
                            if (!src[u]) continue;
                            Store w[kPer];
                            __builtin_memcpy(w, &v[u], sizeof(vec4));
                            for (int j = 0; j < kPer; ++j) {
                                const Acc e = E::load(w[j]);
                                acc[j] = have ? apply_op(a.op, acc[j], e) : e;
                            }
                            have = true;
                        }
                    }
                    if (!have) continue;
                    Store o[kPer];
                    for (int j = 0; j < kPer; ++j) o[j] = E::save(acc[j]);
                    auto* dst = reinterpret_cast<Store*>(a.out) + vi * kPer;
                    if ((reinterpret_cast<uintptr_t>(dst) &
                         (sizeof(vec4) - 1)) == 0) {
                        vec4 packed;
                        __builtin_memcpy(&packed, o, sizeof(vec4));
                        *reinterpret_cast<vec4*>(dst) = packed;
                    } else {
                        for (int j = 0; j < kPer; ++j) dst[j] = o[j];
                    }
                }

                // The elements past the last whole vector.
                for (int64_t i = nvec * kPer + gid; i < a.num_elements;
                     i += gstride) {
                    Acc acc{};
                    bool have = false;
                    for (int r = 0; r < a.num_ranks; ++r) {
                        const uint64_t p = s_src[r];
                        if (!p) continue;
                        const Acc e =
                            E::load(reinterpret_cast<const Store*>(p)[i]);
                        acc = have ? apply_op(a.op, acc, e) : e;
                        have = true;
                    }
                    if (have) reinterpret_cast<Store*>(a.out)[i] = E::save(acc);
                }

                if (!arrive_last(it, a.done_counter + 1, &s_last[0])) return;
                // Every rank may now reuse its staging for the next round.
                post_ready(tid, kCollWGSize, a.peers, a.ack, a.rank,
                           a.num_ranks, a.round);
            });
    });
}

}  // namespace

size_t collective_dtype_size(CollectiveDtype dtype) {
    switch (dtype) {
        case CollectiveDtype::kBFloat16:
        case CollectiveDtype::kFloat16:
            return 2;
        case CollectiveDtype::kInt64:
            return 8;
        default:
            return 4;
    }
}

sycl::event collective_barrier(sycl::queue& q, const CollectiveArgs& args) {
    const CollectiveArgs a = args;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(kCollWGSize, kCollWGSize),
                       [=](sycl::nd_item<1> it) {
                           const int tid = static_cast<int>(it.get_local_id(0));
                           // post_ready releases this rank's earlier stores and
                           // group_acquire takes the peers' -- so a barrier
                           // also orders memory between the ranks, not just
                           // their progress.
                           post_ready(tid, kCollWGSize, a.peers, a.arrive,
                                      a.rank, a.num_ranks, a.round);
                           for (int r = tid; r < a.num_ranks; r += kCollWGSize)
                               if (a.peers.peer_bases[r])
                                   wait_round(a.arrive + r * kReadyStride,
                                              a.active_ranks, r, a.round,
                                              a.timeout_ticks);
                           group_acquire(it);
                       });
    });
}

sycl::event all_reduce_send(sycl::queue& q, const CollectiveArgs& args) {
    const CollectiveArgs a = args;
    // A copy does not care which type it moves, so one kernel serves every
    // one of them: 16 bytes per work-item, and byte by byte for an input
    // that is not 16-byte aligned (a tensor view starting mid-vector) or for
    // a trailing partial vector. Staging itself is page-aligned.
    const size_t bytes =
        static_cast<size_t>(a.num_elements) * collective_dtype_size(a.dtype);
    const bool wide =
        (reinterpret_cast<uintptr_t>(a.x) & (sizeof(vec4) - 1)) == 0;
    const size_t nvec = wide ? bytes / sizeof(vec4) : 0;
    const int num_wgs =
        work_groups(static_cast<int64_t>(wide ? nvec : bytes), a.max_wgs);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> s_last(1, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * kCollWGSize,
                              kCollWGSize),
            [=](sycl::nd_item<1> it) {
                const int tid = static_cast<int>(it.get_local_id(0));
                const size_t gid = it.get_global_id(0);
                const size_t gstride =
                    static_cast<size_t>(num_wgs) * kCollWGSize;

                // Staging is reused every round, so it may only be rewritten
                // once every peer has read the previous round's. Each
                // work-group waits for every rank, so no work-item writes
                // before all of them have acknowledged.
                if (a.ack_round != 0)
                    for (int r = tid; r < a.num_ranks; r += kCollWGSize)
                        if (a.peers.peer_bases[r])
                            wait_round(a.ack + r * kReadyStride, a.active_ranks,
                                       r, a.ack_round, a.timeout_ticks);
                sycl::group_barrier(it.get_group());

                auto* dst = reinterpret_cast<vec4*>(a.stage);
                const auto* src = reinterpret_cast<const vec4*>(a.x);
                for (size_t i = gid; i < nvec; i += gstride) dst[i] = src[i];
                auto* dst_b = a.stage;
                const auto* src_b = static_cast<const uint8_t*>(a.x);
                for (size_t i = nvec * sizeof(vec4) + gid; i < bytes;
                     i += gstride)
                    dst_b[i] = src_b[i];

                if (!arrive_last(it, a.done_counter, &s_last[0])) return;
                post_ready(tid, kCollWGSize, a.peers, a.arrive, a.rank,
                           a.num_ranks, a.round);
            });
    });
}

sycl::event all_reduce_recv(sycl::queue& q, const CollectiveArgs& args) {
    switch (args.dtype) {
        case CollectiveDtype::kBFloat16:
            return all_reduce_recv_impl<ElemBF16>(q, args);
        case CollectiveDtype::kFloat16:
            return all_reduce_recv_impl<ElemF16>(q, args);
        case CollectiveDtype::kInt32:
            return all_reduce_recv_impl<ElemI32>(q, args);
        case CollectiveDtype::kInt64:
            return all_reduce_recv_impl<ElemI64>(q, args);
        default:
            return all_reduce_recv_impl<ElemF32>(q, args);
    }
}

}  // namespace xpu_ep
}  // namespace mooncake
