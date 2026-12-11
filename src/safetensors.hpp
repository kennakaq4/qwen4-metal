#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    U32 = 3,
    I32 = 4,
    I64 = 5,
    U8 = 6,
    Unknown = 255
};

size_t dtype_size(DType dt);
DType parse_dtype(const std::string& s);
float bf16_to_f32(uint16_t u);
uint16_t f32_to_bf16(float f);
float f16_to_f32(uint16_t u);

struct TensorMeta {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    int file_idx = -1;
    uint64_t file_offset = 0; // byte offset from start of safetensors file
    uint64_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

struct MappedFile {
    std::string path;
    int fd = -1;
    int nocache_fd = -1; // F_NOCACHE descriptor for SSD-offloaded pread() without UBC page-cache churn
    void* base = nullptr;
    size_t file_size = 0;
};

class SafetensorsStore {
public:
    SafetensorsStore() = default;
    ~SafetensorsStore();

    SafetensorsStore(const SafetensorsStore&) = delete;
    SafetensorsStore& operator=(const SafetensorsStore&) = delete;

    void open_dir(const std::string& model_dir);
    void close();

    bool has(const std::string& canonical_key) const;
    const TensorMeta* find(const std::string& canonical_key) const;
    const TensorMeta& require(const std::string& canonical_key) const;

    // Direct pointer into mmap'd memory for zero-copy Metal wrapping or CPU reads.
    const void* data_ptr(const TensorMeta& meta) const;
    int file_fd(const TensorMeta& meta) const { return files_[meta.file_idx].fd; }
    int nocache_file_fd(const TensorMeta& meta) const {
        int nfd = files_[meta.file_idx].nocache_fd;
        return nfd >= 0 ? nfd : files_[meta.file_idx].fd;
    }
    const MappedFile& mapped_file(int idx) const { return files_[idx]; }
    size_t num_files() const { return files_.size(); }

    // Advise OS not to cache/prefetch mmap pages for SSD-offloaded tensors (e.g. PLE shards).
    void advise_dontneed(const TensorMeta& meta) const;

    // Read small 1D/scalar tensors directly to float32 / int64 vectors.
    std::vector<float> read_as_f32(const TensorMeta& meta) const;
    std::vector<int64_t> read_as_i64(const TensorMeta& meta) const;

    // Auto-detect whether Qwen4ExpRMSNorm weights are stored as (1+w) or zero-centered w.
    bool detect_ones_centered_rmsnorm(int num_layers) const;
    bool has_per_head_ngram_tables(int layer_idx) const;

    const std::unordered_map<std::string, TensorMeta>& tensors() const { return tensors_; }

private:
    std::vector<MappedFile> files_;
    std::unordered_map<std::string, TensorMeta> tensors_;
    bool is_mlx_lm_layout_ = false;

    static std::string canonicalize_key(const std::string& raw, bool is_mlx_lm);
    void load_file(const std::string& path);
};

} // namespace q4
