#include "safetensors.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32:
        case DType::U32:
        case DType::I32: return 4;
        case DType::F16:
        case DType::BF16: return 2;
        case DType::I64: return 8;
        case DType::U8: return 1;
        default: return 0;
    }
}

DType parse_dtype(const std::string& s) {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "U32") return DType::U32;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    if (s == "U8") return DType::U8;
    return DType::Unknown;
}

float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

SafetensorsStore::~SafetensorsStore() { close(); }

void SafetensorsStore::close() {
    for (auto& mf : files_) {
        if (mf.base && mf.base != MAP_FAILED) {
            munmap(mf.base, mf.file_size);
        }
        if (mf.nocache_fd >= 0) {
            ::close(mf.nocache_fd);
        }
        if (mf.fd >= 0) {
            ::close(mf.fd);
        }
    }
    files_.clear();
    tensors_.clear();
}

static bool starts_with(const std::string& s, const char* prefix) {
    return s.rfind(prefix, 0) == 0;
}

std::string SafetensorsStore::canonicalize_key(const std::string& raw, bool /*is_mlx_lm*/) {
    std::string k = raw;
    // Normalize MTP prefixes to "mtp."
    for (const char* p : {"model.language_model.mtp.", "language_model.mtp.", "model.mtp.", "mtp."}) {
        if (starts_with(k, p)) {
            k = "mtp." + k.substr(std::strlen(p));
            break;
        }
    }
    // Normalize language model prefixes to "language_model.model." / "language_model.lm_head."
    if (starts_with(k, "model.language_model.")) {
        k = "language_model.model." + k.substr(std::strlen("model.language_model."));
    } else if (starts_with(k, "model.layers.") || starts_with(k, "model.embed_tokens.") ||
               starts_with(k, "model.hyper_connection_mixer.") || starts_with(k, "model.norm.")) {
        k = "language_model." + k;
    } else if (starts_with(k, "lm_head.")) {
        k = "language_model." + k;
    }
    // Normalize ".ngram_embedding.shard_N." -> ".ngram_embedding.shards.N."
    const std::string shard_pat = ".ngram_embedding.shard_";
    size_t pos = k.find(shard_pat);
    if (pos != std::string::npos) {
        k.replace(pos, shard_pat.size(), ".ngram_embedding.shards.");
    }
    // Normalize mlx-lm per-head ".ngram_embedding.N." -> ".ngram_embedding.shards.N."
    const std::string ng_pat = ".ngram_embedding.";
    pos = k.find(ng_pat);
    if (pos != std::string::npos) {
        size_t after = pos + ng_pat.size();
        if (after < k.size() && k[after] >= '0' && k[after] <= '9') {
            k.insert(after, "shards.");
        }
    }
    return k;
}

void SafetensorsStore::load_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open safetensors file: " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("Cannot stat safetensors file: " + path);
    }
    size_t fsize = static_cast<size_t>(st.st_size);
    if (fsize < 8) {
        ::close(fd);
        throw std::runtime_error("Truncated safetensors file: " + path);
    }
    void* base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for: " + path);
    }
    int ncfd = ::open(path.c_str(), O_RDONLY);
    if (ncfd >= 0) {
        ::fcntl(ncfd, F_NOCACHE, 1);
    }
    int fidx = static_cast<int>(files_.size());
    files_.push_back(MappedFile{path, fd, ncfd, base, fsize});

    uint64_t header_len = 0;
    std::memcpy(&header_len, base, 8);
    if (8 + header_len > fsize) {
        throw std::runtime_error("Invalid safetensors header length in: " + path);
    }
    std::string_view header_sv(static_cast<const char*>(base) + 8, static_cast<size_t>(header_len));
    Json hdr = Json::parse(header_sv);
    uint64_t data_base = 8 + header_len;

    for (const auto& [raw_key, val] : hdr.as_object()) {
        if (raw_key == "__metadata__") continue;
        if (!val.is_object()) continue;
        if (starts_with(raw_key, "model.layers.")) is_mlx_lm_layout_ = true;

        TensorMeta meta;
        meta.name = canonicalize_key(raw_key, is_mlx_lm_layout_);
        meta.dtype = parse_dtype(val.at("dtype").as_string());
        for (const auto& d : val.at("shape").as_array()) {
            meta.shape.push_back(d.as_int());
        }
        const auto& offs = val.at("data_offsets").as_array();
        uint64_t s0 = static_cast<uint64_t>(offs[0].as_int());
        uint64_t s1 = static_cast<uint64_t>(offs[1].as_int());
        meta.file_idx = fidx;
        meta.file_offset = data_base + s0;
        meta.nbytes = s1 - s0;
        if (meta.file_offset + meta.nbytes > fsize) {
            throw std::runtime_error("Tensor data out of bounds: " + raw_key);
        }
        // Keep raw key alias too if different, so lookup is always deterministic.
        tensors_[meta.name] = meta;
    }
}

void SafetensorsStore::open_dir(const std::string& model_dir) {
    close();
    std::vector<std::string> shard_paths;

    // Prefer model.safetensors.index.json if present.
    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream idx_f(index_path);
    if (idx_f) {
        std::ostringstream ss;
        ss << idx_f.rdbuf();
        Json idx = Json::parse(ss.str());
        std::vector<std::string> unique_files;
        for (const auto& [k, v] : idx.at("weight_map").as_object()) {
            const std::string& fn = v.as_string();
            if (std::find(unique_files.begin(), unique_files.end(), fn) == unique_files.end()) {
                unique_files.push_back(fn);
            }
        }
        std::sort(unique_files.begin(), unique_files.end());
        for (const auto& fn : unique_files) {
            shard_paths.push_back(model_dir + "/" + fn);
        }
    } else {
        DIR* dir = opendir(model_dir.c_str());
        if (!dir) throw std::runtime_error("Cannot open model directory: " + model_dir);
        struct dirent* ent;
        while ((ent = readdir(dir)) != nullptr) {
            std::string name = ent->d_name;
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                shard_paths.push_back(model_dir + "/" + name);
            }
        }
        closedir(dir);
        std::sort(shard_paths.begin(), shard_paths.end());
    }
    if (shard_paths.empty()) {
        throw std::runtime_error("No .safetensors files found in: " + model_dir);
    }
    for (const auto& p : shard_paths) {
        load_file(p);
    }
}

bool SafetensorsStore::has(const std::string& canonical_key) const {
    return tensors_.find(canonical_key) != tensors_.end();
}

const TensorMeta* SafetensorsStore::find(const std::string& canonical_key) const {
    auto it = tensors_.find(canonical_key);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorMeta& SafetensorsStore::require(const std::string& canonical_key) const {
    auto it = tensors_.find(canonical_key);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing required tensor: " + canonical_key);
    }
    return it->second;
}

const void* SafetensorsStore::data_ptr(const TensorMeta& meta) const {
    const auto& mf = files_[meta.file_idx];
    return static_cast<const uint8_t*>(mf.base) + meta.file_offset;
}

void SafetensorsStore::advise_dontneed(const TensorMeta& meta) const {
    const auto& mf = files_[meta.file_idx];
    size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    uintptr_t start = reinterpret_cast<uintptr_t>(mf.base) + meta.file_offset;
    uintptr_t aligned_start = (start + page - 1) & ~(page - 1);
    uintptr_t end = (start + meta.nbytes) & ~(page - 1);
    if (end > aligned_start) {
        madvise(reinterpret_cast<void*>(aligned_start), end - aligned_start, MADV_DONTNEED);
    }
}

std::vector<float> SafetensorsStore::read_as_f32(const TensorMeta& meta) const {
    int64_t n = meta.numel();
    std::vector<float> out(static_cast<size_t>(n));
    const void* ptr = data_ptr(meta);
    if (meta.dtype == DType::F32) {
        std::memcpy(out.data(), ptr, static_cast<size_t>(n) * 4);
    } else if (meta.dtype == DType::BF16) {
        const auto* src = static_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
    } else if (meta.dtype == DType::F16) {
        const auto* src = static_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; ++i) out[i] = f16_to_f32(src[i]);
    } else {
        throw std::runtime_error("Unsupported dtype in read_as_f32 for " + meta.name);
    }
    return out;
}

std::vector<int64_t> SafetensorsStore::read_as_i64(const TensorMeta& meta) const {
    int64_t n = meta.numel();
    std::vector<int64_t> out(static_cast<size_t>(n));
    const void* ptr = data_ptr(meta);
    if (meta.dtype == DType::I64) {
        std::memcpy(out.data(), ptr, static_cast<size_t>(n) * 8);
    } else if (meta.dtype == DType::I32) {
        const auto* src = static_cast<const int32_t*>(ptr);
        for (int64_t i = 0; i < n; ++i) out[i] = src[i];
    } else if (meta.dtype == DType::U32) {
        const auto* src = static_cast<const uint32_t*>(ptr);
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>(src[i]);
    } else {
        throw std::runtime_error("Unsupported dtype in read_as_i64 for " + meta.name);
    }
    return out;
}

bool SafetensorsStore::detect_ones_centered_rmsnorm(int num_layers) const {
    if (is_mlx_lm_layout_) return true;
    std::vector<float> means;
    for (int i = 0; i < num_layers; ++i) {
        std::string key = "language_model.model.layers." + std::to_string(i) +
                          ".attn_hyper_connection.hc_norm.weight";
        const TensorMeta* m = find(key);
        if (!m) continue;
        auto v = read_as_f32(*m);
        double sum = 0.0;
        for (float x : v) sum += x;
        means.push_back(static_cast<float>(sum / std::max<size_t>(1, v.size())));
    }
    if (means.size() < 4) return false;
    std::sort(means.begin(), means.end());
    float median = means[means.size() / 2];
    int ones_votes = 0;
    for (float x : means) if (x > 0.5f) ++ones_votes;
    float vote = static_cast<float>(ones_votes) / static_cast<float>(means.size());
    return vote >= 0.9f && median >= 0.75f && median <= 1.5f;
}

bool SafetensorsStore::has_per_head_ngram_tables(int layer_idx) const {
    if (!is_mlx_lm_layout_) return false;
    std::string k16 = "language_model.model.layers." + std::to_string(layer_idx) +
                      ".ple.ple_embedding.ngram_embedding.shards.16.weight";
    std::string k0 = "language_model.model.layers." + std::to_string(layer_idx) +
                     ".ple.ple_embedding.ngram_embedding.shards.0.weight";
    return has(k0) && !has(k16);
}

} // namespace q4
