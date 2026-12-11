#include "prefix_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <tuple>

namespace q4 {

namespace {

constexpr uint32_t kStateMagic = 0x34514353u; // "SCQ4"
constexpr uint32_t kStateVersionV1 = 1;
constexpr uint32_t kStateVersion = 2; // v2: native Q8 QSA KV + optional BF16 GDN SSM

void mkdir_p(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            ::mkdir(cur.c_str(), 0755);
        }
    }
    ::mkdir(cur.c_str(), 0755);
}

template <typename T>
bool write_pod(std::ofstream& f, const T& v) {
    return static_cast<bool>(f.write(reinterpret_cast<const char*>(&v), sizeof(T)));
}

template <typename T>
bool read_pod(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

template <typename T>
bool write_vec(std::ofstream& f, const std::vector<T>& v) {
    uint64_t n = v.size();
    if (!write_pod(f, n)) return false;
    if (n == 0) return true;
    return static_cast<bool>(f.write(reinterpret_cast<const char*>(v.data()),
                                     static_cast<std::streamsize>(n * sizeof(T))));
}

template <typename T>
bool read_vec(std::ifstream& f, std::vector<T>& v) {
    uint64_t n = 0;
    if (!read_pod(f, n)) return false;
    if (n > (1ULL << 30)) return false;
    v.resize(static_cast<size_t>(n));
    if (n == 0) return true;
    return static_cast<bool>(f.read(reinterpret_cast<char*>(v.data()),
                                    static_cast<std::streamsize>(n * sizeof(T))));
}

} // namespace

size_t HybridStateBlob::approx_bytes() const {
    size_t b = tokens.size() * sizeof(int32_t);
    for (const auto& g : gdn_layers) {
        b += (g.conv_state.size() + g.ssm_state.size()) * sizeof(float) +
             g.ssm_bf16.size() * sizeof(uint16_t);
    }
    for (const auto& p : ple_layers) {
        b += p.history.size() * sizeof(int64_t) + p.conv_state.size() * sizeof(float);
    }
    for (const auto& q : qsa_layers) {
        if (q.is_q8) {
            b += (q.k_q8.size() + q.v_q8.size()) +
                 (q.k_scales.size() + q.v_scales.size()) * sizeof(float);
        } else {
            b += (q.k_bf16.size() + q.v_bf16.size()) * sizeof(uint16_t);
        }
        b += q.ik_raw_bf16.size() * sizeof(uint16_t) + q.ipos.size() * sizeof(int32_t);
    }
    return b + 1024;
}

PrefixSsdCache::PrefixSsdCache(const std::string& cache_dir, uint64_t max_bytes, uint64_t ram_max_bytes)
    : cache_dir_(cache_dir), max_bytes_(max_bytes), ram_max_bytes_(ram_max_bytes) {
    if (!cache_dir_.empty()) {
        mkdir_p(cache_dir_);
    }
}

PrefixSsdCache::~PrefixSsdCache() {
    flush_async_writes();
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(write_mu_);
        if (writer_started_) {
            writer_stop_ = true;
            write_cv_.notify_all();
            to_join = std::move(writer_thread_);
            writer_started_ = false;
        }
    }
    if (to_join.joinable()) to_join.join();
}

void PrefixSsdCache::ensure_writer_locked() const {
    if (writer_started_) return;
    writer_stop_ = false;
    writer_started_ = true;
    writer_thread_ = std::thread([this]() {
        while (true) {
            std::pair<uint64_t, HybridStateBlob> item;
            {
                std::unique_lock<std::mutex> lk(write_mu_);
                write_cv_.wait(lk, [&]() { return writer_stop_ || !write_queue_.empty(); });
                if (write_queue_.empty()) {
                    if (writer_stop_) return;
                    continue;
                }
                item = std::move(write_queue_.front());
                write_queue_.pop_front();
                writer_busy_ = true;
            }
            write_ssd_sync(item.first, item.second);
            {
                std::lock_guard<std::mutex> lk(write_mu_);
                writer_busy_ = false;
                if (write_queue_.empty()) {
                    write_done_cv_.notify_all();
                }
            }
        }
    });
}

void PrefixSsdCache::flush_async_writes() const {
    std::unique_lock<std::mutex> lk(write_mu_);
    if (!writer_started_) return;
    write_done_cv_.wait(lk, [&]() { return write_queue_.empty() && !writer_busy_; });
}

PrefixCacheStats PrefixSsdCache::stats() const {
    std::lock_guard<std::mutex> lk(ram_mu_);
    PrefixCacheStats s = stats_;
    s.ram_bytes_used = ram_used_bytes_;
    return s;
}

size_t PrefixSsdCache::next_checkpoint(size_t pos) {
    if (pos < 256) return ((pos / 64) + 1) * 64;
    if (pos < 4096) return ((pos / 512) + 1) * 512;
    return ((pos / 1024) + 1) * 1024;
}

bool PrefixSsdCache::is_checkpoint(size_t pos) {
    if (pos == 0) return false;
    if (pos <= 256) return (pos % 64) == 0;
    if (pos <= 4096) return (pos % 512) == 0;
    return (pos % 1024) == 0;
}

void PrefixSsdCache::ram_insert_locked(uint64_t h, const HybridStateBlob& blob) const {
    if (ram_max_bytes_ == 0) return;
    size_t sz = blob.approx_bytes();
    if (sz > ram_max_bytes_) return;

    auto it = ram_map_.find(h);
    if (it != ram_map_.end()) {
        ram_used_bytes_ -= it->second.bytes;
        ram_lru_.erase(it->second.lru_it);
        ram_map_.erase(it);
    }
    while (ram_used_bytes_ + sz > ram_max_bytes_ && !ram_lru_.empty()) {
        uint64_t victim = ram_lru_.back();
        ram_lru_.pop_back();
        auto vit = ram_map_.find(victim);
        if (vit != ram_map_.end()) {
            ram_used_bytes_ -= vit->second.bytes;
            ram_map_.erase(vit);
        }
    }
    ram_lru_.push_front(h);
    RamEntry entry;
    entry.hash = h;
    entry.bytes = sz;
    entry.blob = blob;
    entry.lru_it = ram_lru_.begin();
    ram_used_bytes_ += sz;
    ram_map_.emplace(h, std::move(entry));
}

bool PrefixSsdCache::ram_lookup_locked(uint64_t h, uint64_t config_hash,
                                       const int32_t* tokens, size_t len,
                                       HybridStateBlob& out_blob) const {
    auto it = ram_map_.find(h);
    if (it == ram_map_.end()) return false;
    const auto& b = it->second.blob;
    if (b.config_hash != config_hash || b.tokens.size() != len) return false;
    if (std::memcmp(b.tokens.data(), tokens, len * sizeof(int32_t)) != 0) return false;
    ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second.lru_it);
    out_blob = b;
    ++stats_.ram_hits;
    return true;
}

uint64_t PrefixSsdCache::hash_prefix(uint64_t config_hash, const int32_t* tokens, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ config_hash;
    for (size_t i = 0; i < len; ++i) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h ^= x;
        h *= 0x100000001b3ULL;
    }
    h ^= static_cast<uint64_t>(len);
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

std::string PrefixSsdCache::path_for_hash(uint64_t h) const {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx.q4state", static_cast<unsigned long long>(h));
    return cache_dir_ + "/" + buf;
}

bool PrefixSsdCache::save(const HybridStateBlob& blob, bool persist_to_ssd) const {
    if (!enabled() || blob.tokens.empty()) return false;
    uint64_t h = hash_prefix(blob.config_hash, blob.tokens.data(), blob.tokens.size());

    if (ram_max_bytes_ > 0) {
        std::lock_guard<std::mutex> lk(ram_mu_);
        ram_insert_locked(h, blob);
    }

    if (!persist_to_ssd || cache_dir_.empty()) return true;

    // Enqueue onto background SSD writer so prefill TTFT never stalls on disk I/O!
    {
        std::unique_lock<std::mutex> lk(write_mu_);
        ensure_writer_locked();
        if (write_queue_.size() >= kMaxPendingWrites) {
            // Wait only if backlogged beyond kMaxPendingWrites snapshots (keeps memory bounded).
            write_done_cv_.wait(lk, [&]() { return write_queue_.size() < kMaxPendingWrites; });
        }
        write_queue_.emplace_back(h, blob);
    }
    write_cv_.notify_one();
    return true;
}

bool PrefixSsdCache::write_ssd_sync(uint64_t h, const HybridStateBlob& blob) const {
    std::string final_path = path_for_hash(h);
    std::string tmp_path = final_path + ".tmp";

    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    if (!write_pod(f, kStateMagic) || !write_pod(f, kStateVersion) ||
        !write_pod(f, blob.config_hash) || !write_vec(f, blob.tokens)) {
        return false;
    }

    uint64_t n_gdn = blob.gdn_layers.size();
    uint64_t n_ple = blob.ple_layers.size();
    uint64_t n_qsa = blob.qsa_layers.size();
    if (!write_pod(f, n_gdn) || !write_pod(f, n_ple) || !write_pod(f, n_qsa)) return false;

    for (const auto& g : blob.gdn_layers) {
        uint8_t is_bf16 = !g.ssm_bf16.empty() ? 1u : 0u;
        if (!write_vec(f, g.conv_state) || !write_pod(f, is_bf16)) return false;
        if (is_bf16) {
            if (!write_vec(f, g.ssm_bf16)) return false;
        } else {
            if (!write_vec(f, g.ssm_state)) return false;
        }
    }
    for (const auto& p : blob.ple_layers) {
        if (!write_pod(f, p.layer_idx) || !write_vec(f, p.history) || !write_vec(f, p.conv_state)) return false;
    }
    for (const auto& q : blob.qsa_layers) {
        uint8_t is_q8 = q.is_q8 ? 1u : 0u;
        if (!write_pod(f, q.seq_len) || !write_pod(f, is_q8)) return false;
        if (is_q8) {
            if (!write_vec(f, q.k_q8) || !write_vec(f, q.v_q8) ||
                !write_vec(f, q.k_scales) || !write_vec(f, q.v_scales)) {
                return false;
            }
        } else {
            if (!write_vec(f, q.k_bf16) || !write_vec(f, q.v_bf16)) return false;
        }
        if (!write_vec(f, q.ik_raw_bf16) || !write_vec(f, q.ipos)) return false;
    }
    f.close();
    if (!f) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(ram_mu_);
        ++stats_.ssd_writes;
    }
    evict_if_needed(final_path);
    return true;
}

void PrefixSsdCache::evict_if_needed(const std::string& keep_path) const {
    if (cache_dir_.empty() || max_bytes_ == 0) return;

    DIR* dir = ::opendir(cache_dir_.c_str());
    if (!dir) return;

    struct Entry {
        std::string path;
        uint64_t size = 0;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;
    };
    std::vector<Entry> entries;
    uint64_t total_bytes = 0;
    const std::string suffix = ".q4state";

    while (dirent* de = ::readdir(dir)) {
        std::string name = de->d_name;
        if (name.size() <= suffix.size() ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        std::string full = cache_dir_ + "/" + name;
        struct stat st{};
        if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        uint64_t sz = static_cast<uint64_t>(st.st_size);
        total_bytes += sz;
        entries.push_back(Entry{
            std::move(full),
            sz,
            static_cast<int64_t>(st.st_mtimespec.tv_sec),
            static_cast<int64_t>(st.st_mtimespec.tv_nsec),
        });
    }
    ::closedir(dir);

    if (total_bytes <= max_bytes_) return;

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.mtime_sec, a.mtime_nsec, a.path) <
               std::tie(b.mtime_sec, b.mtime_nsec, b.path);
    });

    for (const auto& e : entries) {
        if (total_bytes <= max_bytes_) break;
        if (!keep_path.empty() && e.path == keep_path) continue;
        if (std::remove(e.path.c_str()) == 0) {
            total_bytes = (total_bytes >= e.size) ? (total_bytes - e.size) : 0;
        }
    }
}

bool PrefixSsdCache::load_exact_ssd(uint64_t h, uint64_t config_hash, const int32_t* tokens, size_t len,
                                    HybridStateBlob& out_blob) const {
    if (cache_dir_.empty()) return false;
    std::string path = path_for_hash(h);
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    uint32_t magic = 0, ver = 0;
    uint64_t chash = 0;
    if (!read_pod(f, magic) || magic != kStateMagic || !read_pod(f, ver) ||
        (ver != kStateVersionV1 && ver != kStateVersion) ||
        !read_pod(f, chash) || chash != config_hash) {
        return false;
    }
    std::vector<int32_t> saved_toks;
    if (!read_vec(f, saved_toks) || saved_toks.size() != len) return false;
    if (std::memcmp(saved_toks.data(), tokens, len * sizeof(int32_t)) != 0) return false;

    uint64_t n_gdn = 0, n_ple = 0, n_qsa = 0;
    if (!read_pod(f, n_gdn) || !read_pod(f, n_ple) || !read_pod(f, n_qsa)) return false;

    out_blob.config_hash = chash;
    out_blob.tokens = std::move(saved_toks);
    out_blob.gdn_layers.clear();
    out_blob.gdn_layers.resize(static_cast<size_t>(n_gdn));
    out_blob.ple_layers.clear();
    out_blob.ple_layers.resize(static_cast<size_t>(n_ple));
    out_blob.qsa_layers.clear();
    out_blob.qsa_layers.resize(static_cast<size_t>(n_qsa));

    for (auto& g : out_blob.gdn_layers) {
        if (!read_vec(f, g.conv_state)) return false;
        if (ver == kStateVersionV1) {
            if (!read_vec(f, g.ssm_state)) return false;
        } else {
            uint8_t is_bf16 = 0;
            if (!read_pod(f, is_bf16)) return false;
            if (is_bf16) {
                if (!read_vec(f, g.ssm_bf16)) return false;
            } else {
                if (!read_vec(f, g.ssm_state)) return false;
            }
        }
    }
    for (auto& p : out_blob.ple_layers) {
        if (!read_pod(f, p.layer_idx) || !read_vec(f, p.history) || !read_vec(f, p.conv_state)) return false;
    }
    for (auto& q : out_blob.qsa_layers) {
        if (!read_pod(f, q.seq_len)) return false;
        if (ver == kStateVersionV1) {
            q.is_q8 = false;
            if (!read_vec(f, q.k_bf16) || !read_vec(f, q.v_bf16) ||
                !read_vec(f, q.ik_raw_bf16) || !read_vec(f, q.ipos)) {
                return false;
            }
        } else {
            uint8_t is_q8 = 0;
            if (!read_pod(f, is_q8)) return false;
            q.is_q8 = (is_q8 != 0);
            if (q.is_q8) {
                if (!read_vec(f, q.k_q8) || !read_vec(f, q.v_q8) ||
                    !read_vec(f, q.k_scales) || !read_vec(f, q.v_scales)) {
                    return false;
                }
            } else {
                if (!read_vec(f, q.k_bf16) || !read_vec(f, q.v_bf16)) return false;
            }
            if (!read_vec(f, q.ik_raw_bf16) || !read_vec(f, q.ipos)) return false;
        }
    }
    // Touch mtime on cache hit so LRU eviction preserves hot prefixes.
    ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
    return true;
}

size_t PrefixSsdCache::load_longest_prefix(uint64_t config_hash,
                                           const std::vector<int32_t>& tokens,
                                           HybridStateBlob& out_blob,
                                           size_t /*block_stride*/) const {
    if (!enabled() || tokens.size() < 2) return 0;
    // Never match the entire prompt so at least 1 token runs to produce logits for next-token sampling.
    size_t max_len = tokens.size() - 1;

    // 1. Check RAM L1 first across ALL cached prefix lengths <= max_len (longest match wins, <1ms, zero SSD I/O!).
    size_t best_ram_len = 0;
    if (ram_max_bytes_ > 0) {
        std::lock_guard<std::mutex> lk(ram_mu_);
        std::vector<size_t> ram_lens;
        ram_lens.reserve(ram_map_.size());
        for (const auto& [_, entry] : ram_map_) {
            size_t l = entry.blob.tokens.size();
            if (l > 0 && l <= max_len) ram_lens.push_back(l);
        }
        std::sort(ram_lens.begin(), ram_lens.end(), std::greater<size_t>());
        ram_lens.erase(std::unique(ram_lens.begin(), ram_lens.end()), ram_lens.end());
        for (size_t L : ram_lens) {
            uint64_t h = hash_prefix(config_hash, tokens.data(), L);
            if (ram_lookup_locked(h, config_hash, tokens.data(), L, out_blob)) {
                best_ram_len = L;
                break;
            }
        }
        // Exact repeat hit in RAM L1 -> no need to touch SSD at all!
        if (best_ram_len == max_len || cache_dir_.empty()) {
            return best_ram_len;
        }
    }

    if (cache_dir_.empty()) return best_ram_len;

    // Ensure any in-flight background SSD writes have finished before probing SSD L2.
    flush_async_writes();

    // 2. Check SSD L2 ONLY for lengths strictly longer than best_ram_len:
    //    exact max_len first, then descending adaptive checkpoints (1024 -> 512 -> 64).
    std::vector<size_t> candidates;
    candidates.push_back(max_len);
    for (size_t L = next_checkpoint(0); L < max_len; L = next_checkpoint(L)) {
        if (L > best_ram_len) candidates.push_back(L);
    }
    std::sort(candidates.begin(), candidates.end(), std::greater<size_t>());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

    for (size_t L : candidates) {
        if (L <= best_ram_len) break;
        uint64_t h = hash_prefix(config_hash, tokens.data(), L);
        HybridStateBlob ssd_blob;
        if (load_exact_ssd(h, config_hash, tokens.data(), L, ssd_blob)) {
            {
                std::lock_guard<std::mutex> lk(ram_mu_);
                ++stats_.ssd_hits;
                ram_insert_locked(h, ssd_blob);
            }
            out_blob = std::move(ssd_blob);
            return L;
        }
    }
    return best_ram_len;
}

} // namespace q4
