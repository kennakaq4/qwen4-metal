#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace q4 {

// Opaque GPU buffer handle (wraps id<MTLBuffer> with optional byte offset for zero-copy slices).
struct GpuSlice {
    void* mtl_buf = nullptr; // non-owning raw pointer to id<MTLBuffer>
    size_t offset = 0;
    size_t nbytes = 0;

    bool valid() const { return mtl_buf != nullptr; }
    GpuSlice sub(size_t add_offset, size_t sub_bytes) const {
        return GpuSlice{mtl_buf, offset + add_offset, sub_bytes};
    }
};

// Owning RAII shared unified-memory Metal buffer.
class GpuBuffer {
public:
    GpuBuffer() = default;
    ~GpuBuffer();
    GpuBuffer(GpuBuffer&& other) noexcept;
    GpuBuffer& operator=(GpuBuffer&& other) noexcept;
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    void reset();
    bool valid() const { return mtl_buf_ != nullptr; }
    size_t nbytes() const { return nbytes_; }
    void* contents() const { return contents_; }
    GpuSlice slice(size_t off = 0, size_t len = 0) const {
        return GpuSlice{mtl_buf_, off, len ? len : (nbytes_ - off)};
    }

private:
    friend class MetalRuntime;
    void* mtl_buf_ = nullptr; // retained CFBridgingRetain(id<MTLBuffer>)
    void* contents_ = nullptr;
    size_t nbytes_ = 0;
};

struct Dim3 {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;
};

class MetalRuntime {
public:
    MetalRuntime();
    ~MetalRuntime();

    MetalRuntime(const MetalRuntime&) = delete;
    MetalRuntime& operator=(const MetalRuntime&) = delete;

    std::string device_name() const;
    uint64_t recommended_working_set_bytes() const;
    uint64_t max_buffer_length() const;

    GpuBuffer alloc(size_t nbytes);
    GpuBuffer alloc_with_data(const void* data, size_t nbytes);
    // Wraps a page-aligned mmap region with zero copy if supported; falls back to copy if needed.
    GpuBuffer wrap_mmap(const void* page_aligned_ptr, size_t file_size);

    // Command buffer batching: all dispatches between begin_batch() and end_batch_and_wait()
    // execute on one MTLCommandBuffer + MTLComputeCommandEncoder with zero host stalls.
    void begin_batch();
    void dispatch(const char* kernel_name,
                  Dim3 grid_groups,
                  Dim3 tg_threads,
                  const GpuSlice* buffers,
                  size_t num_buffers,
                  const void* bytes_arg = nullptr,
                  size_t bytes_len = 0,
                  uint32_t bytes_index = 0);
    void dispatch_threads(const char* kernel_name,
                          Dim3 grid_threads,
                          Dim3 tg_threads,
                          const GpuSlice* buffers,
                          size_t num_buffers,
                          const void* bytes_arg = nullptr,
                          size_t bytes_len = 0,
                          uint32_t bytes_index = 0);
    void dispatch_indirect(const char* kernel_name,
                           GpuSlice indirect_buf,
                           Dim3 tg_threads,
                           const GpuSlice* buffers,
                           size_t num_buffers,
                           const void* bytes_arg = nullptr,
                           size_t bytes_len = 0,
                           uint32_t bytes_index = 0);
    // Explicit buffer memory barrier inside the active concurrent compute encoder.
    void barrier();
    // Convenience for copying between GPU buffers inside the active batch (uses blit or wait-free copy).
    void copy_buffer(GpuSlice src, GpuSlice dst, size_t nbytes);
    void zero_buffer(GpuSlice dst, size_t nbytes);
    void end_batch_async();
    void end_batch_and_wait();

    // Direct CPU-side memset/memcpy on unified memory when GPU is idle.
    static void* raw_ptr(GpuSlice s);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace q4
