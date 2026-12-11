#include "ple_ssd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace q4 {

namespace {

constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kSplitMixM2 = 0x94D049BB133111EBULL;
constexpr uint64_t kPrime1 = 10007ULL;

uint64_t splitmix64(uint64_t v) {
    v += kSplitMixGamma;
    v = (v ^ (v >> 30)) * kSplitMixM1;
    v = (v ^ (v >> 27)) * kSplitMixM2;
    return v ^ (v >> 31);
}

bool is_prime(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

int64_t find_nth_prime_after(int64_t start, int count) {
    int64_t p = start;
    for (int i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p)) ++p;
    }
    return p;
}

std::vector<int64_t> build_layer_multipliers(int64_t unigram_vocab_size,
                                             int ngram_size,
                                             int ple_layer_index,
                                             int64_t seed) {
    uint64_t max_long = (1ULL << 63) - 1ULL;
    uint64_t denom = static_cast<uint64_t>(std::max<int64_t>(unigram_vocab_size, 1));
    uint64_t multiplier_max = max_long / denom;
    uint64_t half_bound = std::max<uint64_t>(1, multiplier_max / 2);
    uint64_t base_seed = static_cast<uint64_t>(seed) + kPrime1 * static_cast<uint64_t>(ple_layer_index);
    std::vector<int64_t> m(static_cast<size_t>(ngram_size));
    for (int i = 0; i < ngram_size; ++i) {
        uint64_t val = base_seed + kSplitMixGamma * static_cast<uint64_t>(i + 1);
        m[i] = static_cast<int64_t>(2ULL * (splitmix64(val) % half_bound) + 1ULL);
    }
    return m;
}

void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, out + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) {
            throw std::runtime_error("pread failed on PLE safetensors shard");
        }
        done += static_cast<size_t>(r);
    }
}

float read_scalar_elem(const uint8_t* buf, size_t idx, DType dt) {
    if (dt == DType::BF16) {
        uint16_t u;
        std::memcpy(&u, buf + idx * 2, 2);
        return bf16_to_f32(u);
    }
    if (dt == DType::F16) {
        uint16_t u;
        std::memcpy(&u, buf + idx * 2, 2);
        return f16_to_f32(u);
    }
    float f;
    std::memcpy(&f, buf + idx * 4, 4);
    return f;
}

} // namespace

void PleSsdTable::init(const Qwen4Config& cfg,
                       const SafetensorsStore& store,
                       int layer_idx,
                       int ple_layer_index,
                       bool ssd_offload,
                       size_t hot_cache_mb) {
    ngram_size_ = cfg.ngram_size;
    context_len_ = ngram_size_ - 1;
    heads_per_ngram_ = cfg.heads_per_ngram;
    ngram_heads_ = context_len_ * heads_per_ngram_;
    ple_embed_dim_ = cfg.ple_embed_dim;
    head_dim_ = ple_embed_dim_ / ngram_heads_;
    eos_token_id_ = cfg.primary_eos_token_id;
    ssd_offload_ = ssd_offload;

    std::string ple_prefix = "language_model.model.layers." + std::to_string(layer_idx) +
                             ".ple.ple_embedding";
    std::string ng_prefix = ple_prefix + ".ngram_embedding";

    // Prefer exact constants stored in checkpoint; fall back to exact deterministic computation.
    if (const TensorMeta* m = store.find(ple_prefix + ".layer_multipliers")) {
        multipliers_ = store.read_as_i64(*m);
    } else {
        multipliers_ = build_layer_multipliers(cfg.vocab_size, ngram_size_, ple_layer_index, cfg.seed);
    }
    if (const TensorMeta* vs = store.find(ple_prefix + ".ngram_heads_vocab_sizes")) {
        head_vocab_sizes_ = store.read_as_i64(*vs);
    } else {
        head_vocab_sizes_.resize(ngram_heads_);
        for (int h = 0; h < ngram_heads_; ++h) {
            int global_h = ple_layer_index * ngram_heads_ + h;
            head_vocab_sizes_[h] = find_nth_prime_after(cfg.ngram_vocab_size_base - 1, global_h + 1);
        }
    }
    if (const TensorMeta* ho = store.find(ple_prefix + ".ngram_heads_offsets")) {
        head_offsets_ = store.read_as_i64(*ho);
    } else {
        head_offsets_.resize(ngram_heads_);
        int64_t off = 0;
        for (int h = 0; h < ngram_heads_; ++h) {
            head_offsets_[h] = off;
            off += head_vocab_sizes_[h];
        }
    }
    if (const TensorMeta* ws = store.find(ng_prefix + ".weight_scale")) {
        auto v = store.read_as_f32(*ws);
        weight_scale_ = v.empty() ? 1.0f : v[0];
    } else {
        weight_scale_ = 1.0f;
    }

    // Discover all shards: ngram_embedding.shards.0, 1, ...
    shards_.clear();
    shard_ends_.clear();
    int64_t row_cursor = 0;
    for (int s = 0;; ++s) {
        std::string sp = ng_prefix + ".shards." + std::to_string(s);
        const TensorMeta* w = store.find(sp + ".weight");
        if (!w) break;

        PleShardMeta meta;
        meta.row_start = row_cursor;
        meta.num_rows = w->shape[0];
        meta.head_dim = head_dim_;
        meta.weight_fd = ssd_offload_ ? store.nocache_file_fd(*w) : store.file_fd(*w);
        meta.weight_offset = w->file_offset;
        meta.weight_dtype = w->dtype;
        meta.weight_row_bytes = static_cast<size_t>(w->nbytes / static_cast<uint64_t>(meta.num_rows));
        meta.weight_mmap = store.data_ptr(*w);

        const TensorMeta* sc = store.find(sp + ".scales");
        const TensorMeta* bi = store.find(sp + ".biases");
        if (sc && bi) {
            meta.quantized = true;
            int64_t packed_cols = w->shape[1];
            int64_t num_groups = sc->shape[1];
            meta.group_size = static_cast<int>(head_dim_ / num_groups);
            meta.bits = static_cast<int>((packed_cols * 32) / head_dim_);
            meta.scales_fd = ssd_offload_ ? store.nocache_file_fd(*sc) : store.file_fd(*sc);
            meta.scales_offset = sc->file_offset;
            meta.scales_dtype = sc->dtype;
            meta.scales_row_bytes = static_cast<size_t>(sc->nbytes / static_cast<uint64_t>(meta.num_rows));
            meta.scales_mmap = store.data_ptr(*sc);
            meta.biases_fd = ssd_offload_ ? store.nocache_file_fd(*bi) : store.file_fd(*bi);
            meta.biases_offset = bi->file_offset;
            meta.biases_dtype = bi->dtype;
            meta.biases_row_bytes = static_cast<size_t>(bi->nbytes / static_cast<uint64_t>(meta.num_rows));
            meta.biases_mmap = store.data_ptr(*bi);
        }

        if (ssd_offload_) {
            store.advise_dontneed(*w);
            if (sc) store.advise_dontneed(*sc);
            if (bi) store.advise_dontneed(*bi);
        }

        row_cursor += meta.num_rows;
        shards_.push_back(meta);
        shard_ends_.push_back(row_cursor);
    }

    if (shards_.empty()) {
        throw std::runtime_error("No PLE ngram_embedding shards found under " + ng_prefix);
    }

    size_t raw_row_bytes = shards_[0].weight_row_bytes +
                           (shards_[0].quantized ? (shards_[0].scales_row_bytes + shards_[0].biases_row_bytes) : 0);
    size_t row_cache_bytes = raw_row_bytes + 64;
    max_cache_rows_ = (hot_cache_mb * 1024ULL * 1024ULL) / std::max<size_t>(1, row_cache_bytes);
    row_cache_.clear();
    lru_order_.clear();
    stats_ = {};
}

PleSsdTable::~PleSsdTable() {
    stop_pool();
}

void PleSsdTable::ensure_pool() {
    if (pool_started_) return;
    pool_stop_ = false;
    pool_started_ = true;
    workers_.reserve(kNumWorkers);
    for (size_t wi = 0; wi < kNumWorkers; ++wi) {
        workers_.emplace_back([this, wi]() {
            uint64_t seen_epoch = 0;
            while (true) {
                std::function<void(size_t, size_t)> job;
                {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || job_epoch_ > seen_epoch; });
                    if (pool_stop_) return;
                    seen_epoch = job_epoch_;
                    job = current_job_;
                }
                job(wi, kNumWorkers);
                {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (--active_workers_ == 0) {
                        pool_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void PleSsdTable::stop_pool() {
    if (!pool_started_) return;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    pool_started_ = false;
}

void PleSsdTable::run_parallel(size_t n_items, const std::function<void(size_t, size_t)>& fn) {
    ensure_pool();
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        current_job_ = [&](size_t wi, size_t nw) {
            size_t begin = (n_items * wi) / nw;
            size_t end = (n_items * (wi + 1)) / nw;
            if (begin < end) fn(begin, end);
        };
        active_workers_ = kNumWorkers;
        ++job_epoch_;
    }
    pool_cv_.notify_all();
    std::unique_lock<std::mutex> lk(pool_mu_);
    pool_done_cv_.wait(lk, [&]() { return active_workers_ == 0; });
}

void PleSsdTable::compute_ngram_indices(const std::vector<int64_t>& prev_history,
                                        const int32_t* input_ids,
                                        int seq_len,
                                        std::vector<int64_t>& out_indices) const {
    const int hist_len = context_len_ + seq_len;
    std::vector<int64_t> history(static_cast<size_t>(hist_len), eos_token_id_);
    for (int i = 0; i < context_len_ && i < static_cast<int>(prev_history.size()); ++i) {
        history[i] = prev_history[i];
    }
    for (int i = 0; i < seq_len; ++i) {
        history[context_len_ + i] = static_cast<int64_t>(input_ids[i]);
    }

    // Exact _shift_right_ignore_eos for shift = 0 .. ngram_size - 1
    std::vector<int64_t> prev_eos(static_cast<size_t>(hist_len), -1);
    int64_t last_eos = -1;
    for (int i = 0; i < hist_len; ++i) {
        prev_eos[i] = last_eos;
        if (history[i] == eos_token_id_) {
            last_eos = i;
        }
    }

    std::vector<std::vector<int64_t>> shifted(static_cast<size_t>(ngram_size_),
                                              std::vector<int64_t>(static_cast<size_t>(hist_len)));
    shifted[0] = history;
    for (int s = 1; s < ngram_size_; ++s) {
        for (int i = 0; i < hist_len; ++i) {
            int64_t pos_in_seg = i - (prev_eos[i] + 1);
            int64_t src = i - s;
            shifted[s][i] = (pos_in_seg >= s && src >= 0) ? history[src] : eos_token_id_;
        }
    }

    out_indices.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(ngram_heads_));
    for (int t = 0; t < seq_len; ++t) {
        int pos = context_len_ + t;
        for (int ng = 2; ng <= ngram_size_; ++ng) {
            int start_h = (ng - 2) * heads_per_ngram_;
            int64_t mixed = shifted[0][pos] * multipliers_[0];
            for (int p = 1; p < ng; ++p) {
                mixed ^= (shifted[p][pos] * multipliers_[p]);
            }
            for (int h = 0; h < heads_per_ngram_; ++h) {
                int head_idx = start_h + h;
                int64_t mod = head_vocab_sizes_[head_idx];
                // Python/NumPy modulo semantics (always non-negative when mod > 0)
                int64_t rem = mixed % mod;
                if (rem < 0) rem += mod;
                out_indices[static_cast<size_t>(t) * ngram_heads_ + head_idx] =
                    rem + head_offsets_[head_idx];
            }
        }
    }
}

size_t PleSsdTable::locate_shard_idx(int64_t global_row, int64_t& local_row) const {
    auto it = std::upper_bound(shard_ends_.begin(), shard_ends_.end(), global_row);
    size_t idx = static_cast<size_t>(it - shard_ends_.begin());
    if (idx >= shards_.size()) {
        throw std::runtime_error("PLE row out of bounds: " + std::to_string(global_row));
    }
    local_row = global_row - shards_[idx].row_start;
    return idx;
}

void PleSsdTable::read_raw_row(const PleShardMeta& sh, int64_t local_row, uint8_t* dst_raw) const {
    if (ssd_offload_) {
        pread_exact(sh.weight_fd, dst_raw, sh.weight_row_bytes,
                    sh.weight_offset + static_cast<uint64_t>(local_row) * sh.weight_row_bytes);
        if (sh.quantized) {
            uint8_t* sb = dst_raw + sh.weight_row_bytes;
            uint8_t* bb = sb + sh.scales_row_bytes;
            pread_exact(sh.scales_fd, sb, sh.scales_row_bytes,
                        sh.scales_offset + static_cast<uint64_t>(local_row) * sh.scales_row_bytes);
            pread_exact(sh.biases_fd, bb, sh.biases_row_bytes,
                        sh.biases_offset + static_cast<uint64_t>(local_row) * sh.biases_row_bytes);
        }
    } else {
        std::memcpy(dst_raw,
                    static_cast<const uint8_t*>(sh.weight_mmap) + static_cast<size_t>(local_row) * sh.weight_row_bytes,
                    sh.weight_row_bytes);
        if (sh.quantized) {
            uint8_t* sb = dst_raw + sh.weight_row_bytes;
            uint8_t* bb = sb + sh.scales_row_bytes;
            std::memcpy(sb,
                        static_cast<const uint8_t*>(sh.scales_mmap) + static_cast<size_t>(local_row) * sh.scales_row_bytes,
                        sh.scales_row_bytes);
            std::memcpy(bb,
                        static_cast<const uint8_t*>(sh.biases_mmap) + static_cast<size_t>(local_row) * sh.biases_row_bytes,
                        sh.biases_row_bytes);
        }
    }
}

void PleSsdTable::dequant_raw_row(const PleShardMeta& sh, const uint8_t* raw, float* dst_f32) const {
    const uint8_t* w_ptr = raw;
    if (!sh.quantized) {
        for (int i = 0; i < sh.head_dim; ++i) {
            dst_f32[i] = read_scalar_elem(w_ptr, static_cast<size_t>(i), sh.weight_dtype) * weight_scale_;
        }
        return;
    }

    const uint8_t* s_ptr = raw + sh.weight_row_bytes;
    const uint8_t* b_ptr = s_ptr + sh.scales_row_bytes;
    const int bits = sh.bits;
    const int gs = sh.group_size;
    const int num_groups = sh.head_dim / gs;

    if (bits == 4) {
        for (int g = 0; g < num_groups; ++g) {
            float sc = read_scalar_elem(s_ptr, static_cast<size_t>(g), sh.scales_dtype);
            float bi = read_scalar_elem(b_ptr, static_cast<size_t>(g), sh.biases_dtype);
            int base = g * gs;
            const uint8_t* wb = w_ptr + (base >> 1);
            for (int j = 0; j < gs; j += 2) {
                uint8_t byte = wb[j >> 1];
                dst_f32[base + j] = (static_cast<float>(byte & 0x0Fu) * sc + bi) * weight_scale_;
                dst_f32[base + j + 1] = (static_cast<float>(byte >> 4) * sc + bi) * weight_scale_;
            }
        }
        return;
    }
    if (bits == 8) {
        for (int g = 0; g < num_groups; ++g) {
            float sc = read_scalar_elem(s_ptr, static_cast<size_t>(g), sh.scales_dtype);
            float bi = read_scalar_elem(b_ptr, static_cast<size_t>(g), sh.biases_dtype);
            int base = g * gs;
            const uint8_t* wb = w_ptr + base;
            for (int j = 0; j < gs; ++j) {
                dst_f32[base + j] = (static_cast<float>(wb[j]) * sc + bi) * weight_scale_;
            }
        }
        return;
    }

    const uint32_t mask = (1u << bits) - 1u;
    for (int g = 0; g < num_groups; ++g) {
        float sc = read_scalar_elem(s_ptr, static_cast<size_t>(g), sh.scales_dtype);
        float bi = read_scalar_elem(b_ptr, static_cast<size_t>(g), sh.biases_dtype);
        int base = g * gs;
        for (int j = 0; j < gs; ++j) {
            int idx = base + j;
            int bit_pos = idx * bits;
            int byte_idx = bit_pos >> 3;
            int bit_off = bit_pos & 7;
            uint32_t word = 0;
            size_t avail = sh.weight_row_bytes - static_cast<size_t>(byte_idx);
            std::memcpy(&word, w_ptr + byte_idx, std::min<size_t>(4, avail));
            uint32_t q = (word >> bit_off) & mask;
            dst_f32[idx] = (static_cast<float>(q) * sc + bi) * weight_scale_;
        }
    }
}

void PleSsdTable::fetch_row_uncached(int64_t global_row, float* dst_f32) const {
    int64_t local_row = 0;
    const PleShardMeta& sh = shards_[locate_shard_idx(global_row, local_row)];
    size_t raw_bytes = sh.weight_row_bytes + (sh.quantized ? (sh.scales_row_bytes + sh.biases_row_bytes) : 0);
    uint8_t stack_buf[2560];
    std::vector<uint8_t> heap_buf;
    uint8_t* raw = (raw_bytes <= sizeof(stack_buf)) ? stack_buf : (heap_buf.resize(raw_bytes), heap_buf.data());
    read_raw_row(sh, local_row, raw);
    dequant_raw_row(sh, raw, dst_f32);
}

void PleSsdTable::gather(const std::vector<int64_t>& prev_history,
                         const int32_t* input_ids,
                         int seq_len,
                         std::vector<float>& out_embeds,
                         std::vector<int64_t>& next_history) {
    std::vector<int64_t> indices;
    compute_ngram_indices(prev_history, input_ids, seq_len, indices);

    // Update rolling token history window (last context_len_ tokens).
    next_history.assign(static_cast<size_t>(context_len_), eos_token_id_);
    int total_len = context_len_ + seq_len;
    for (int i = 0; i < context_len_; ++i) {
        int src = total_len - context_len_ + i;
        if (src < context_len_) {
            next_history[i] = (src < static_cast<int>(prev_history.size())) ? prev_history[src] : eos_token_id_;
        } else {
            next_history[i] = static_cast<int64_t>(input_ids[src - context_len_]);
        }
    }

    out_embeds.resize(static_cast<size_t>(seq_len) * static_cast<size_t>(ple_embed_dim_));
    const size_t total_rows = indices.size();
    stats_.lookups += total_rows;

    // Resident mode or no cache: fast direct gather.
    if (!ssd_offload_ || max_cache_rows_ == 0) {
        for (size_t i = 0; i < total_rows; ++i) {
            fetch_row_uncached(indices[i], out_embeds.data() + i * head_dim_);
        }
        return;
    }

    // SSD offload mode: check compact raw-byte LRU hot cache first, batch-prefetch misses in parallel.
    std::vector<size_t> miss_positions;
    std::vector<int64_t> unique_misses;
    std::unordered_map<int64_t, size_t> miss_map;

    for (size_t i = 0; i < total_rows; ++i) {
        int64_t row_id = indices[i];
        auto it = row_cache_.find(row_id);
        if (it != row_cache_.end()) {
            ++stats_.cache_hits;
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
            dequant_raw_row(shards_[it->second.shard_idx], it->second.raw.data(),
                            out_embeds.data() + i * head_dim_);
        } else {
            miss_positions.push_back(i);
            if (miss_map.find(row_id) == miss_map.end()) {
                miss_map[row_id] = unique_misses.size();
                unique_misses.push_back(row_id);
            }
        }
    }

    if (unique_misses.empty()) return;

    const size_t n_miss = unique_misses.size();
    stats_.ssd_reads += n_miss;
    stats_.ssd_bytes += n_miss * shards_[0].weight_row_bytes;

    struct FetchedRow {
        uint16_t shard_idx = 0;
        std::vector<uint8_t> raw;
    };
    std::vector<FetchedRow> fetched_raw(n_miss);
    std::vector<float> fetched_f32(n_miss * static_cast<size_t>(head_dim_));

    auto fetch_range = [&](size_t begin, size_t end) {
        for (size_t idx = begin; idx < end; ++idx) {
            int64_t local_row = 0;
            size_t sidx = locate_shard_idx(unique_misses[idx], local_row);
            const PleShardMeta& sh = shards_[sidx];
            size_t rbytes = sh.weight_row_bytes + (sh.quantized ? (sh.scales_row_bytes + sh.biases_row_bytes) : 0);
            fetched_raw[idx].shard_idx = static_cast<uint16_t>(sidx);
            fetched_raw[idx].raw.resize(rbytes);
            read_raw_row(sh, local_row, fetched_raw[idx].raw.data());
            dequant_raw_row(sh, fetched_raw[idx].raw.data(), fetched_f32.data() + idx * head_dim_);
        }
    };

    // Persistent worker pool parallelizes pread() even for small T=1 decode / T=4 verify misses!
    if (n_miss >= 4) {
        run_parallel(n_miss, fetch_range);
    } else {
        fetch_range(0, n_miss);
    }

    // Populate output & insert compact raw bytes into LRU hot cache.
    for (size_t pos : miss_positions) {
        int64_t row_id = indices[pos];
        size_t u = miss_map[row_id];
        std::memcpy(out_embeds.data() + pos * head_dim_, fetched_f32.data() + u * head_dim_,
                    static_cast<size_t>(head_dim_) * sizeof(float));
    }

    for (size_t u = 0; u < n_miss; ++u) {
        int64_t row_id = unique_misses[u];
        if (row_cache_.size() >= max_cache_rows_ && !lru_order_.empty()) {
            int64_t victim = lru_order_.back();
            lru_order_.pop_back();
            row_cache_.erase(victim);
        }
        lru_order_.push_front(row_id);
        CacheEntry entry;
        entry.shard_idx = fetched_raw[u].shard_idx;
        entry.raw = std::move(fetched_raw[u].raw);
        entry.lru_it = lru_order_.begin();
        row_cache_.emplace(row_id, std::move(entry));
    }
}

// ============================================================================
// MoeExpertStreamer: SSD-streamed active-expert gatherer + raw-byte LRU cache
// ============================================================================

MoeExpertStreamer::MoeExpertStreamer(size_t /*cache_mb*/) {}

MoeExpertStreamer::~MoeExpertStreamer() {
    stop_pool();
}

void MoeExpertStreamer::ensure_pool() {
    if (pool_started_) return;
    pool_stop_ = false;
    pool_started_ = true;
    workers_.reserve(kNumWorkers);
    for (size_t wi = 0; wi < kNumWorkers; ++wi) {
        workers_.emplace_back([this, wi]() {
            uint64_t seen_epoch = 0;
            while (true) {
                std::function<void(size_t, size_t)> job;
                {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || job_epoch_ > seen_epoch; });
                    if (pool_stop_) return;
                    seen_epoch = job_epoch_;
                    job = current_job_;
                }
                job(wi, kNumWorkers);
                {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (--active_workers_ == 0) {
                        pool_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void MoeExpertStreamer::stop_pool() {
    if (!pool_started_) return;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    pool_started_ = false;
}

void MoeExpertStreamer::run_parallel(size_t n_items, const std::function<void(size_t, size_t)>& fn) {
    ensure_pool();
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        current_job_ = [&](size_t wi, size_t nw) {
            size_t begin = (n_items * wi) / nw;
            size_t end = (n_items * (wi + 1)) / nw;
            if (begin < end) fn(begin, end);
        };
        active_workers_ = kNumWorkers;
        ++job_epoch_;
    }
    pool_cv_.notify_all();
    std::unique_lock<std::mutex> lk(pool_mu_);
    pool_done_cv_.wait(lk, [&]() { return active_workers_ == 0; });
}

int MoeExpertStreamer::add_gpu_pool(int total_layers, uint32_t max_experts, const SsdGpuPoolView& view) {
    GpuSlotPool p;
    p.view = view;
    p.max_experts = max_experts;
    size_t n_slots = view.num_slots;
    if (view.enable_lru && n_slots > 0 && total_layers > 0 && max_experts > 0) {
        p.key_to_slot.assign(static_cast<size_t>(total_layers) * max_experts, -1);
        p.slot_key.assign(n_slots, -1);
        p.prev.resize(n_slots);
        p.next.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) {
            p.prev[i] = (i == 0) ? -1 : static_cast<int32_t>(i - 1);
            p.next[i] = (i + 1 == n_slots) ? -1 : static_cast<int32_t>(i + 1);
        }
        p.head = 0;
        p.tail = static_cast<int32_t>(n_slots - 1);
    }
    int id = static_cast<int>(pools_.size());
    pools_.push_back(std::move(p));
    return id;
}

bool MoeExpertStreamer::resolve_gpu_pool_experts(int pool_id,
                                                 int layer_id,
                                                 const SsdMoeProjMeta& gate,
                                                 const SsdMoeProjMeta& up,
                                                 const SsdMoeProjMeta& down,
                                                 const uint32_t* uniq_experts,
                                                 size_t num_uniq,
                                                 uint32_t* out_slots,
                                                 const std::function<void()>& on_before_ssd_io) {
    if (num_uniq == 0) return false;
    auto& pool = pools_.at(static_cast<size_t>(pool_id));
    stats_.lookups += num_uniq;

    miss_indices_scratch_.clear();
    if (pool.view.enable_lru && !pool.key_to_slot.empty()) {
        // Pass 1: O(1) zero-copy cache hit resolution!
        for (size_t i = 0; i < num_uniq; ++i) {
            int32_t key = static_cast<int32_t>(static_cast<uint32_t>(layer_id) * pool.max_experts + uniq_experts[i]);
            int32_t slot = pool.key_to_slot[static_cast<size_t>(key)];
            if (slot >= 0) {
                ++stats_.cache_hits;
                pool.touch_mru(slot);
                out_slots[i] = static_cast<uint32_t>(slot);
            } else {
                miss_indices_scratch_.push_back(i);
            }
        }
        if (miss_indices_scratch_.empty()) {
            return false; // 100% cache hit: 0 bytes copied, 0 syscalls, 0 thread wakeups!
        }

        // Pass 2: Claim victim LRU slots for misses (all hits were just moved to head, so tail is safe!).
        for (size_t mi : miss_indices_scratch_) {
            int32_t slot = pool.tail;
            int32_t old_key = pool.slot_key[static_cast<size_t>(slot)];
            if (old_key >= 0) {
                pool.key_to_slot[static_cast<size_t>(old_key)] = -1;
            }
            int32_t new_key = static_cast<int32_t>(static_cast<uint32_t>(layer_id) * pool.max_experts + uniq_experts[mi]);
            pool.slot_key[static_cast<size_t>(slot)] = new_key;
            pool.key_to_slot[static_cast<size_t>(new_key)] = slot;
            pool.touch_mru(slot);
            out_slots[mi] = static_cast<uint32_t>(slot);
        }
    } else {
        miss_indices_scratch_.resize(num_uniq);
        for (size_t i = 0; i < num_uniq; ++i) {
            miss_indices_scratch_[i] = i;
            out_slots[i] = static_cast<uint32_t>(i);
        }
    }

    const size_t n_miss = miss_indices_scratch_.size();
    const size_t slab_bytes = gate.total_expert_bytes() + up.total_expert_bytes() + down.total_expert_bytes();
    stats_.ssd_reads += n_miss;
    stats_.ssd_bytes += n_miss * slab_bytes;

    if (on_before_ssd_io) {
        on_before_ssd_io();
    }

    auto read_proj_direct = [](const SsdMoeProjMeta& pm, uint32_t e, uint32_t slot,
                               void* w_base, void* s_base, void* b_base) {
        pread_exact(pm.w_fd, static_cast<uint8_t*>(w_base) + static_cast<size_t>(slot) * pm.w_expert_bytes,
                    pm.w_expert_bytes, pm.w_offset + static_cast<uint64_t>(e) * pm.w_expert_bytes);
        if (pm.s_expert_bytes > 0) {
            pread_exact(pm.s_fd, static_cast<uint8_t*>(s_base) + static_cast<size_t>(slot) * pm.s_expert_bytes,
                        pm.s_expert_bytes, pm.s_offset + static_cast<uint64_t>(e) * pm.s_expert_bytes);
        }
        if (pm.b_expert_bytes > 0) {
            pread_exact(pm.b_fd, static_cast<uint8_t*>(b_base) + static_cast<size_t>(slot) * pm.b_expert_bytes,
                        pm.b_expert_bytes, pm.b_offset + static_cast<uint64_t>(e) * pm.b_expert_bytes);
        }
    };

    // Fan out across (miss_idx, proj_id in {gate, up, down}) = n_miss * 3 parallel NVMe queue jobs!
    // Even a SINGLE missed expert (n_miss == 1) reads gate, up, and down across 3 NVMe threads concurrently!
    const size_t total_jobs = n_miss * 3;
    const auto* miss_ptr = miss_indices_scratch_.data();
    const SsdGpuPoolView vw = pool.view;
    auto job_fn = [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; ++j) {
            size_t mi = miss_ptr[j / 3];
            size_t proj = j % 3;
            uint32_t e = uniq_experts[mi];
            uint32_t slot = out_slots[mi];
            if (proj == 0) {
                read_proj_direct(gate, e, slot, vw.gw, vw.gs, vw.gb);
            } else if (proj == 1) {
                read_proj_direct(up, e, slot, vw.uw, vw.us, vw.ub);
            } else {
                read_proj_direct(down, e, slot, vw.dw, vw.ds, vw.db);
            }
        }
    };

    if (total_jobs >= 3) {
        run_parallel(total_jobs, job_fn);
    } else {
        job_fn(0, total_jobs);
    }
    return true;
}

} // namespace q4
