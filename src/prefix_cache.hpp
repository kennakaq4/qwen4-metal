#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace q4 {

// Serialized hybrid prefix state for Qwen4-35B-A3B (GDN + PLE + QSA).
// Supports 2-tier caching: ultra-fast RAM L1 LRU (zero SSD I/O for Claude Code / multi-turn agents)
// backed by persistent async SSD L2 LRU (.q4state files).
struct HybridStateBlob {
    uint64_t config_hash = 0;
    std::vector<int32_t> tokens;

    struct GdnLayerBlob {
        std::vector<float> conv_state; // [conv_kernel - 1, conv_dim]
        std::vector<float> ssm_state;  // [Hv, Dv, Dk] (FP32; or empty when ssm_bf16 is populated)
        std::vector<uint16_t> ssm_bf16;
    };
    struct PleLayerBlob {
        int layer_idx = -1;
        std::vector<int64_t> history;    // [ngram_size - 1]
        std::vector<float> conv_state;   // [(ple_conv_k - 1) * ngram_size, hc_count * D]
    };
    struct QsaLayerBlob {
        int32_t seq_len = 0;
        bool is_q8 = false;
        std::vector<uint16_t> k_bf16;      // [Hkv, seq_len, head_dim] (when !is_q8)
        std::vector<uint16_t> v_bf16;      // [Hkv, seq_len, head_dim] (when !is_q8)
        std::vector<int8_t> k_q8;          // [Hkv, seq_len, head_dim] (when is_q8)
        std::vector<int8_t> v_q8;          // [Hkv, seq_len, head_dim] (when is_q8)
        std::vector<float> k_scales;       // [Hkv, seq_len] (when is_q8)
        std::vector<float> v_scales;       // [Hkv, seq_len] (when is_q8)
        std::vector<uint16_t> ik_raw_bf16; // [seq_len, indexer_head_dim]
        std::vector<int32_t> ipos;         // [seq_len]
    };

    std::vector<GdnLayerBlob> gdn_layers;
    std::vector<PleLayerBlob> ple_layers;
    std::vector<QsaLayerBlob> qsa_layers;

    size_t approx_bytes() const;
};

struct PrefixCacheStats {
    uint64_t ram_hits = 0;
    uint64_t ssd_hits = 0;
    uint64_t ssd_writes = 0;
    uint64_t ram_bytes_used = 0;
};

class PrefixSsdCache {
public:
    static constexpr uint64_t kDefaultMaxBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kDefaultRamMaxBytes = 0; // Set >0 (e.g. 2 GiB on 48GB Mac) for RAM L1 cache.

    explicit PrefixSsdCache(const std::string& cache_dir = "",
                            uint64_t max_bytes = kDefaultMaxBytes,
                            uint64_t ram_max_bytes = kDefaultRamMaxBytes);
    ~PrefixSsdCache();
    PrefixSsdCache(const PrefixSsdCache&) = delete;
    PrefixSsdCache& operator=(const PrefixSsdCache&) = delete;

    bool enabled() const { return !cache_dir_.empty() || ram_max_bytes_ > 0; }
    bool ssd_enabled() const { return !cache_dir_.empty(); }
    bool ram_enabled() const { return ram_max_bytes_ > 0; }
    const std::string& dir() const { return cache_dir_; }
    uint64_t max_bytes() const { return max_bytes_; }
    uint64_t ram_max_bytes() const { return ram_max_bytes_; }
    PrefixCacheStats stats() const;

    static uint64_t hash_prefix(uint64_t config_hash, const int32_t* tokens, size_t len);

    // Next SSD checkpoint boundary strictly greater than `pos` (64-step up to 256, 512-step up to 4096, 1024-step above).
    static size_t next_checkpoint(size_t pos);
    static bool is_checkpoint(size_t pos);

    // Save state snapshot for exact token prefix into RAM L1 (sync) and optionally SSD L2 (async background writer).
    bool save(const HybridStateBlob& blob, bool persist_to_ssd = true) const;

    // Wait for all pending background SSD writes to complete (also called automatically in ~PrefixSsdCache).
    void flush_async_writes() const;

    // Find and load the longest cached prefix matching tokens[0..len).
    // Checks RAM L1 first (all stored lengths, <1ms, zero disk I/O), then SSD L2 at checkpoint boundaries.
    size_t load_longest_prefix(uint64_t config_hash,
                               const std::vector<int32_t>& tokens,
                               HybridStateBlob& out_blob,
                               size_t block_stride = 64) const;

private:
    struct RamEntry {
        uint64_t hash = 0;
        size_t bytes = 0;
        HybridStateBlob blob;
        std::list<uint64_t>::iterator lru_it;
    };

    std::string cache_dir_;
    uint64_t max_bytes_ = kDefaultMaxBytes;
    uint64_t ram_max_bytes_ = 0;

    mutable std::mutex ram_mu_;
    mutable std::list<uint64_t> ram_lru_;
    mutable std::unordered_map<uint64_t, RamEntry> ram_map_;
    mutable uint64_t ram_used_bytes_ = 0;
    mutable PrefixCacheStats stats_{};

    // Single background writer thread for non-blocking SSD checkpoint persistence.
    static constexpr size_t kMaxPendingWrites = 4;
    mutable std::mutex write_mu_;
    mutable std::condition_variable write_cv_;
    mutable std::condition_variable write_done_cv_;
    mutable std::deque<std::pair<uint64_t, HybridStateBlob>> write_queue_;
    mutable std::thread writer_thread_;
    mutable bool writer_started_ = false;
    mutable bool writer_stop_ = false;
    mutable bool writer_busy_ = false;

    void ensure_writer_locked() const;
    bool write_ssd_sync(uint64_t h, const HybridStateBlob& blob) const;
    std::string path_for_hash(uint64_t h) const;
    void ram_insert_locked(uint64_t h, const HybridStateBlob& blob) const;
    bool ram_lookup_locked(uint64_t h, uint64_t config_hash, const int32_t* tokens, size_t len,
                           HybridStateBlob& out_blob) const;
    bool load_exact_ssd(uint64_t h, uint64_t config_hash, const int32_t* tokens, size_t len,
                        HybridStateBlob& out_blob) const;
    void evict_if_needed(const std::string& keep_path = "") const;
};

} // namespace q4
