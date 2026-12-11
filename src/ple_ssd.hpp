#pragma once

#include "config.hpp"
#include "safetensors.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace q4 {

struct PleShardMeta {
    int64_t row_start = 0;
    int64_t num_rows = 0;
    int head_dim = 0;
    bool quantized = false;
    int bits = 0;
    int group_size = 64;

    int weight_fd = -1;
    uint64_t weight_offset = 0;
    size_t weight_row_bytes = 0;
    DType weight_dtype = DType::Unknown;
    const void* weight_mmap = nullptr;

    int scales_fd = -1;
    uint64_t scales_offset = 0;
    size_t scales_row_bytes = 0;
    DType scales_dtype = DType::Unknown;
    const void* scales_mmap = nullptr;

    int biases_fd = -1;
    uint64_t biases_offset = 0;
    size_t biases_row_bytes = 0;
    DType biases_dtype = DType::Unknown;
    const void* biases_mmap = nullptr;
};

struct PleStats {
    uint64_t lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t ssd_bytes = 0;
};

// Per-projection SSD descriptor for an offloaded SwitchGLU MoE tensor [E, out_features, ...].
struct SsdMoeProjMeta {
    int w_fd = -1;
    uint64_t w_offset = 0;
    size_t w_expert_bytes = 0;

    int s_fd = -1;
    uint64_t s_offset = 0;
    size_t s_expert_bytes = 0;

    int b_fd = -1;
    uint64_t b_offset = 0;
    size_t b_expert_bytes = 0;

    size_t total_expert_bytes() const { return w_expert_bytes + s_expert_bytes + b_expert_bytes; }
};

struct MoeSsdStats {
    uint64_t lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t ssd_bytes = 0;
};

struct SsdGpuPoolView {
    void* gw = nullptr; void* gs = nullptr; void* gb = nullptr;
    void* uw = nullptr; void* us = nullptr; void* ub = nullptr;
    void* dw = nullptr; void* ds = nullptr; void* db = nullptr;
    size_t num_slots = 0;
    bool enable_lru = true;
};

// Zero-copy Unified-Memory SSD active-expert streamer with O(1) flat-array GPU slot LRU and 8-thread F_NOCACHE pread() pool.
// On cache hits, zero bytes are copied (returns persistent MTLBuffer slot indices directly);
// on cache misses, parallel NVMe pread() writes straight into victim MTLBuffer slots with zero intermediate heap slabs.
class MoeExpertStreamer {
public:
    explicit MoeExpertStreamer(size_t cache_mb = 512);
    ~MoeExpertStreamer();
    MoeExpertStreamer(const MoeExpertStreamer&) = delete;
    MoeExpertStreamer& operator=(const MoeExpertStreamer&) = delete;

    int add_gpu_pool(int total_layers, uint32_t max_experts, const SsdGpuPoolView& view);

    // Resolves `uniq_experts[0..num_uniq-1]` into persistent GPU pool slot indices `out_slots[0..num_uniq-1]`.
    // Returns true if any SSD pread() was performed (`on_before_ssd_io` is invoked right before I/O begins).
    bool resolve_gpu_pool_experts(int pool_id,
                                  int layer_id,
                                  const SsdMoeProjMeta& gate,
                                  const SsdMoeProjMeta& up,
                                  const SsdMoeProjMeta& down,
                                  const uint32_t* uniq_experts,
                                  size_t num_uniq,
                                  uint32_t* out_slots,
                                  const std::function<void()>& on_before_ssd_io = nullptr);

    MoeSsdStats stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    static constexpr size_t kNumWorkers = 8;

    struct GpuSlotPool {
        SsdGpuPoolView view{};
        uint32_t max_experts = 0;
        std::vector<int32_t> key_to_slot; // [total_layers * max_experts] -> slot_id or -1
        std::vector<int32_t> slot_key;    // [num_slots] -> key or -1
        std::vector<int32_t> prev;        // [num_slots] doubly-linked flat array LRU
        std::vector<int32_t> next;        // [num_slots]
        int32_t head = -1;
        int32_t tail = -1;

        void touch_mru(int32_t s) {
            if (s == head) return;
            int32_t p = prev[static_cast<size_t>(s)];
            int32_t n = next[static_cast<size_t>(s)];
            if (p >= 0) next[static_cast<size_t>(p)] = n;
            if (n >= 0) prev[static_cast<size_t>(n)] = p;
            if (s == tail) tail = p;
            prev[static_cast<size_t>(s)] = -1;
            next[static_cast<size_t>(s)] = head;
            if (head >= 0) prev[static_cast<size_t>(head)] = s;
            head = s;
            if (tail < 0) tail = s;
        }
    };

    std::vector<GpuSlotPool> pools_;
    std::vector<size_t> miss_indices_scratch_;
    MoeSsdStats stats_{};

    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    std::vector<std::thread> workers_;
    bool pool_started_ = false;
    bool pool_stop_ = false;
    uint64_t job_epoch_ = 0;
    size_t active_workers_ = 0;
    std::function<void(size_t, size_t)> current_job_;

    void ensure_pool();
    void stop_pool();
    void run_parallel(size_t n_items, const std::function<void(size_t, size_t)>& fn);
};

// SSD-offloaded Per-Layer N-gram Embedding (PLE) table with an in-RAM LRU row cache.
// Keeps ~10.5 GB of 4-bit N-gram weights out of Unified Memory on 32-48GB Macs.
class PleSsdTable {
public:
    PleSsdTable() = default;
    ~PleSsdTable();
    PleSsdTable(const PleSsdTable&) = delete;
    PleSsdTable& operator=(const PleSsdTable&) = delete;

    void init(const Qwen4Config& cfg,
              const SafetensorsStore& store,
              int layer_idx,
              int ple_layer_index,
              bool ssd_offload,
              size_t hot_cache_mb = 256);

    // Compute exact hashed row indices [T, ngram_heads] for input_ids given previous context_len tokens.
    void compute_ngram_indices(const std::vector<int64_t>& prev_history,
                               const int32_t* input_ids,
                               int seq_len,
                               std::vector<int64_t>& out_indices) const;

    // Gather embeddings for input_ids -> float32 [seq_len, ple_embed_dim], also returns updated history.
    void gather(const std::vector<int64_t>& prev_history,
                const int32_t* input_ids,
                int seq_len,
                std::vector<float>& out_embeds,
                std::vector<int64_t>& next_history);

    int context_len() const { return context_len_; }
    int ngram_heads() const { return ngram_heads_; }
    int ple_embed_dim() const { return ple_embed_dim_; }
    int64_t eos_token_id() const { return eos_token_id_; }
    bool ssd_offload() const { return ssd_offload_; }
    size_t max_cache_rows() const { return max_cache_rows_; }
    PleStats stats() const { return stats_; }

private:
    int ngram_size_ = 3;
    int context_len_ = 2;
    int heads_per_ngram_ = 8;
    int ngram_heads_ = 16;
    int ple_embed_dim_ = 2048;
    int head_dim_ = 128;
    int64_t eos_token_id_ = 248044;
    float weight_scale_ = 1.0f;
    bool ssd_offload_ = true;

    std::vector<int64_t> multipliers_;
    std::vector<int64_t> head_vocab_sizes_;
    std::vector<int64_t> head_offsets_;
    std::vector<PleShardMeta> shards_;
    std::vector<int64_t> shard_ends_;

    // Compact LRU row cache storing raw quantized/native shard bytes (4-6x more rows than FP32, bit-exact!).
    size_t max_cache_rows_ = 0;
    std::list<int64_t> lru_order_;
    struct CacheEntry {
        uint16_t shard_idx = 0;
        std::vector<uint8_t> raw; // [weight_row_bytes | scales_row_bytes | biases_row_bytes]
        std::list<int64_t>::iterator lru_it;
    };
    std::unordered_map<int64_t, CacheEntry> row_cache_;
    PleStats stats_;

    // Persistent worker pool for low-latency parallel pread() (avoids per-call thread spawn overhead).
    static constexpr size_t kNumWorkers = 4;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::condition_variable pool_done_cv_;
    std::vector<std::thread> workers_;
    bool pool_started_ = false;
    bool pool_stop_ = false;
    uint64_t job_epoch_ = 0;
    size_t active_workers_ = 0;
    std::function<void(size_t, size_t)> current_job_;

    void ensure_pool();
    void stop_pool();
    void run_parallel(size_t n_items, const std::function<void(size_t, size_t)>& fn);

    size_t locate_shard_idx(int64_t global_row, int64_t& local_row) const;
    void read_raw_row(const PleShardMeta& sh, int64_t local_row, uint8_t* dst_raw) const;
    void dequant_raw_row(const PleShardMeta& sh, const uint8_t* raw, float* dst_f32) const;
    void fetch_row_uncached(int64_t global_row, float* dst_f32) const;
};

} // namespace q4
