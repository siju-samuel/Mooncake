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

// The Intel XPU Mooncake EP collectives that are not dispatch or combine: a
// rank barrier and an all-reduce over the EP group. They share the flag
// protocol and the pull-not-push shape of the dispatch and combine kernels
// (see xpu_ep_kernels.cpp) but live in a shared buffer of their own, so the
// dispatch and combine buffer keeps both its size and its layout.

#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

#include "xpu_ep_sync.h"

namespace mooncake {
namespace xpu_ep {

// What an all-reduce can reduce. Appended to, never renumbered: the Python
// wrapper passes these values through.
enum class CollectiveDtype {
    kFloat32 = 0,
    kBFloat16 = 1,
    kFloat16 = 2,
    kInt32 = 3,
    kInt64 = 4,
};

enum class CollectiveOp { kSum = 0, kMax = 1, kMin = 2 };

size_t collective_dtype_size(CollectiveDtype dtype);

// One round's worth of staging. Fixed, so a bigger reduction never has to
// resize a buffer peers have already mapped: a reduction longer than this
// runs in back-to-back rounds of it.
constexpr size_t kCollectiveStageBytes = 4u << 20;

// The collective buffer, shared with every peer exactly like the EP buffer:
//   arrive[num_ranks]  one cache line per rank, written by that rank
//   ack[num_ranks]     one cache line per rank, written by that rank
//   stage              this rank's contribution to the current round, read by
//                      the peers
// Flags carry the round number rather than a 0/1 ready bit, so no round has
// to clear what an earlier one wrote: a rank waits for a flag to *reach* its
// round. A reduction's round also acknowledges the previous one, which is
// what lets a single staging area be reused round after round.
struct CollectiveLayout {
    int* arrive;
    int* ack;
    uint8_t* stage;

    CollectiveLayout(void* base, int num_ranks) {
        auto* b = static_cast<uint8_t*>(base);
        const size_t flag_bytes =
            round_up(static_cast<size_t>(num_ranks) * kLineBytes, 4096);
        arrive = reinterpret_cast<int*>(b);
        ack = reinterpret_cast<int*>(b + flag_bytes);
        stage = b + 2 * flag_bytes;
    }
};

inline size_t collective_buffer_bytes(int num_ranks) {
    return 2 * round_up(static_cast<size_t>(num_ranks) * kLineBytes, 4096) +
           kCollectiveStageBytes;
}

struct CollectiveArgs {
    const void* x;  // this rank's input for this round
    void* out;      // where this rank's result goes; may alias x
    int32_t* active_ranks;
    int* arrive;
    int* ack;
    uint8_t* stage;
    // Two arrival counters: [0] for the send kernel, [1] for the receive.
    int* done_counter;
    PeerView peers;
    int64_t num_elements;  // in this round
    // This round, and the round whose staging the peers must have consumed
    // before this one may overwrite it (0: none yet). Rounds are numbered
    // from 1 and only grow.
    int32_t round;
    int32_t ack_round;
    int rank, num_ranks;
    CollectiveDtype dtype;
    CollectiveOp op;
    int64_t timeout_ticks;
    int max_wgs;
};

// Posts this rank's round and waits for every rank to reach it. Both a rank
// barrier and the memory barrier that goes with it: stores issued before it
// are visible to a peer's loads issued after it.
sycl::event collective_barrier(sycl::queue& q, const CollectiveArgs& args);

// An all-reduce round, as a send kernel and a receive kernel like dispatch
// and combine: the send stages this rank's input and flags the peers, the
// receive waits for theirs, reduces every rank's staging into `out` and
// acknowledges the round. Each rank reduces in rank order, so every rank
// produces bit-identical results.
sycl::event all_reduce_send(sycl::queue& q, const CollectiveArgs& args);
sycl::event all_reduce_recv(sycl::queue& q, const CollectiveArgs& args);

}  // namespace xpu_ep
}  // namespace mooncake
