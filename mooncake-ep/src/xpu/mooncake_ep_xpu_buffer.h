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

#pragma once

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <vector>

#include "xpu_ep_collectives.h"
#include "xpu_ep_common.h"
#include "xpu_ep_kernels.h"
#include "xpu_ipc.h"

namespace mooncake {
namespace xpu_ep {

// Stream pointers from Python are the `sycl::queue*` behind a torch.xpu
// stream (`torch.xpu.Stream.sycl_queue`).
class XpuEventHandle {
   public:
    explicit XpuEventHandle(uint64_t stream_ptr = 0);
    explicit XpuEventHandle(sycl::event event) : event_(std::move(event)) {}
    void current_stream_wait(uint64_t stream_ptr) const;
    void synchronize() { event_.wait(); }

   private:
    sycl::event event_;
};

// Intel XPU implementation of the native Mooncake EP Buffer for ranks on one
// node. It exposes the same methods as the CUDA MooncakeEpBuffer so that
// mooncake_ep_buffer.Buffer drives both; there is no RDMA path, so
// ibgda_disabled() is always true and peers are reached over Level Zero IPC.
class MooncakeEpXpuBuffer {
   public:
    using Hook = std::optional<std::function<void()>>;
    using Result = std::tuple<std::optional<XpuEventHandle>, Hook>;

    MooncakeEpXpuBuffer(int rank, int num_ranks, int64_t num_ep_buffer_bytes,
                        bool disable_p2p, uint64_t stream_ptr);
    ~MooncakeEpXpuBuffer();

    bool ibgda_disabled() const { return true; }
    bool p2p_enabled() const { return p2p_enabled_; }
    bool is_roce() const { return false; }
    bool use_fast_path() const;

    std::vector<int32_t> get_ipc_handle();
    void sync_nvlink_ipc_handles(
        const std::vector<std::vector<int32_t>>& remote_handles,
        const std::vector<int>& active_ranks_mask);

    Result dispatch(uint64_t x_ptr, uint64_t topk_idx_ptr,
                    uint64_t active_ranks_ptr, int num_tokens, int hidden,
                    int num_topk, int num_max_dispatch_tokens_per_rank,
                    int num_experts, int timeout_us, bool use_fp8,
                    uint64_t packed_recv_x_ptr,
                    uint64_t packed_recv_x_scales_ptr,
                    uint64_t packed_recv_count_ptr,
                    uint64_t packed_recv_src_info_ptr,
                    uint64_t packed_recv_layout_range_ptr, bool async,
                    bool return_recv_hook, uint64_t compute_stream_ptr,
                    uint64_t topk_weights_ptr, bool with_topk_weights);

    Result combine(uint64_t x_ptr, uint64_t topk_idx_ptr,
                   uint64_t topk_weights_ptr, uint64_t src_info_ptr,
                   uint64_t layout_range_ptr, uint64_t active_ranks_ptr,
                   int num_local_experts, int num_combined_tokens, int hidden,
                   int num_topk, int num_max_dispatch_tokens_per_rank,
                   int num_experts, int timeout_us, bool zero_copy,
                   uint64_t combined_x_ptr, bool async, bool return_recv_hook,
                   uint64_t compute_stream_ptr);

    // ---- Collectives over the EP group other than dispatch and combine ----
    //
    // They run in a shared buffer of their own, so the dispatch and combine
    // buffer keeps both its size and its layout, and a buffer that never
    // reduces pays nothing: the collective buffer is allocated by the first
    // get_collective_ipc_handle() call. Sharing it works exactly like the EP
    // buffer's: the caller exchanges the handle over its process group and
    // passes every rank's back to sync_collective_ipc_handles(). The handle
    // carries this rank's round counter too, so a group that re-syncs
    // continues from the highest round any of its ranks has reached.
    std::vector<int32_t> get_collective_ipc_handle();
    void sync_collective_ipc_handles(
        const std::vector<std::vector<int32_t>>& remote_handles,
        const std::vector<int>& active_ranks_mask);
    // Whether barrier() and all_reduce() can run natively: every peer's
    // collective buffer is mapped and readable (trivially true at one rank).
    bool collectives_ready() const;

    // Every rank of the group must call these in the same order and, for
    // all_reduce(), with the same element count and type: they advance a
    // round counter that the ranks keep in step with each other.
    //
    // Both are enqueued on `compute_stream_ptr` and return an event only when
    // `async` is set, as dispatch and combine do. A rank that does not reach
    // the round before `timeout_us` is dropped from `active_ranks` (an int32
    // tensor of num_ranks entries, which the caller must keep alive until the
    // kernels finish) and left out of the reduction.
    std::optional<XpuEventHandle> barrier(uint64_t active_ranks_ptr,
                                          int timeout_us, bool async,
                                          uint64_t compute_stream_ptr);

    // Reduces `num_elements` elements of `x_ptr` across the group with `op`
    // and writes the result to `out_ptr` in every rank; `out_ptr` may be
    // `x_ptr`. A reduction longer than one round's staging runs in
    // consecutive rounds.
    std::optional<XpuEventHandle> all_reduce(
        uint64_t x_ptr, uint64_t out_ptr, int64_t num_elements,
        CollectiveDtype dtype, CollectiveOp op, uint64_t active_ranks_ptr,
        int timeout_us, bool async, uint64_t compute_stream_ptr);

   private:
    sycl::queue& queueFor(uint64_t stream_ptr);
    // Both need mu_ held.
    void orderAfterLast(sycl::queue& q);
    RecvTable recvTable(int slot);
    int64_t timeoutTicks(int timeout_us) const;
    int64_t* topkShadow(int slot) const;
    int32_t* slotShadow(int slot) const;
    void checkShape(int hidden, int num_topk,
                    int num_max_dispatch_tokens_per_rank,
                    int num_experts) const;
    void requireCollectives() const;
    // Needs mu_ held.
    CollectiveArgs collectiveArgs(uint64_t active_ranks_ptr, int timeout_us);

    int rank_, num_ranks_;
    int64_t num_ep_buffer_bytes_;
    bool p2p_enabled_;
    sycl::queue queue_;
    std::unique_ptr<XpuIpcBuffer> ipc_;
    uint8_t* workspace_ = nullptr;
    int64_t clock_mhz_;
    int max_wgs_;

    std::mutex mu_;
    int buffer_idx_ = 0;
    // The last kernel launched and its queue: every launch is ordered after
    // it, so calls run in issue order whichever streams they come from.
    sycl::event last_event_;
    std::optional<sycl::queue> last_queue_;
    // Each dispatch's slot for its top-k snapshot, shared with the CUDA
    // buffer, and whether that dispatch had top-k weights, so its combine
    // reads pre-reduced rows.
    DispatchSlots dispatch_slots_;
    std::array<bool, kTopkShadowSlots> slot_reduced_{};
    // recv_table_ints(num_ranks) per slot, allocated by the first dispatch
    // given top-k weights.
    int32_t* recv_tables_ = nullptr;

    // The collective buffer, and the rounds run in it: the last one posted,
    // and the last one that staged data, which the next such round waits for
    // the peers to have read before it overwrites that staging.
    std::unique_ptr<XpuIpcBuffer> coll_;
    int32_t coll_round_ = 0;
    int32_t coll_data_round_ = 0;
};

}  // namespace xpu_ep
}  // namespace mooncake
