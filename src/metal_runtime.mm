#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kernels_metal_src.hpp"
#include "metal_runtime.hpp"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unistd.h>

namespace q4 {

GpuBuffer::~GpuBuffer() { reset(); }

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept
    : mtl_buf_(other.mtl_buf_), contents_(other.contents_), nbytes_(other.nbytes_) {
    other.mtl_buf_ = nullptr;
    other.contents_ = nullptr;
    other.nbytes_ = 0;
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        mtl_buf_ = other.mtl_buf_;
        contents_ = other.contents_;
        nbytes_ = other.nbytes_;
        other.mtl_buf_ = nullptr;
        other.contents_ = nullptr;
        other.nbytes_ = 0;
    }
    return *this;
}

void GpuBuffer::reset() {
    if (mtl_buf_) {
        CFRelease(mtl_buf_);
        mtl_buf_ = nullptr;
        contents_ = nullptr;
        nbytes_ = 0;
    }
}

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
    size_t operator()(const char* s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct MetalRuntime::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>, TransparentStringHash, std::equal_to<>> pipelines;

    id<MTLCommandBuffer> cmd_buf = nil;
    id<MTLCommandBuffer> pending_async_cb = nil;
    id<MTLComputeCommandEncoder> compute_enc = nil;
    id<MTLComputePipelineState> bound_pso = nil;
    std::string_view last_name{};
    id<MTLComputePipelineState> last_pso = nil;

    id<MTLComputePipelineState> get_pipeline(const char* name) {
        std::string_view sv(name);
        if (last_pso && sv == last_name) return last_pso;

        auto it = pipelines.find(sv);
        if (it != pipelines.end()) {
            last_name = it->first;
            last_pso = it->second;
            return it->second;
        }

        @autoreleasepool {
            NSString* fn_name = [NSString stringWithUTF8String:name];
            id<MTLFunction> fn = [library newFunctionWithName:fn_name];
            if (!fn) {
                throw std::runtime_error(std::string("Missing Metal kernel function: ") + name);
            }
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
                throw std::runtime_error(std::string("Pipeline compile error for ") + name + ": " + msg);
            }
            auto [ins_it, _] = pipelines.emplace(std::string(sv), pso);
            last_name = ins_it->first;
            last_pso = pso;
            return pso;
        }
    }

    void bind_pipeline(const char* name) {
        id<MTLComputePipelineState> pso = get_pipeline(name);
        if (pso != bound_pso) {
            [compute_enc setComputePipelineState:pso];
            bound_pso = pso;
        }
    }

    void ensure_compute_encoder() {
        if (!cmd_buf) {
            throw std::runtime_error("MetalRuntime dispatch called outside begin_batch()");
        }
        if (!compute_enc) {
            compute_enc = [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            bound_pso = nil;
        }
    }

    void flush_compute_encoder() {
        if (compute_enc) {
            [compute_enc endEncoding];
            compute_enc = nil;
            bound_pso = nil;
        }
    }
};

MetalRuntime::MetalRuntime() : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            throw std::runtime_error("No Metal GPU device available on this Mac");
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("Failed to create Metal command queue");
        }

        std::string src_str;
        const char* override_path = std::getenv("Q4_METAL_PATH");
        if (override_path && override_path[0] != '\0') {
            std::ifstream f(override_path);
            if (!f) throw std::runtime_error(std::string("Cannot open Q4_METAL_PATH: ") + override_path);
            std::ostringstream ss;
            ss << f.rdbuf();
            src_str = ss.str();
        } else {
            src_str = kMetalKernelSource;
        }

        NSString* source = [NSString stringWithUTF8String:src_str.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        impl_->library = [impl_->device newLibraryWithSource:source options:opts error:&err];
        if (!impl_->library) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            throw std::runtime_error("Metal shader compilation failed:\n" + msg);
        }
    }
}

MetalRuntime::~MetalRuntime() = default;

std::string MetalRuntime::device_name() const {
    @autoreleasepool {
        return [[impl_->device name] UTF8String];
    }
}

uint64_t MetalRuntime::recommended_working_set_bytes() const {
    return static_cast<uint64_t>([impl_->device recommendedMaxWorkingSetSize]);
}

uint64_t MetalRuntime::max_buffer_length() const {
    return static_cast<uint64_t>([impl_->device maxBufferLength]);
}

GpuBuffer MetalRuntime::alloc(size_t nbytes) {
    @autoreleasepool {
        size_t alloc_size = std::max<size_t>(nbytes, 16);
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:alloc_size
                                                       options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(alloc_size) + " bytes)");
        }
        GpuBuffer out;
        out.mtl_buf_ = (void*)CFBridgingRetain(buf);
        out.contents_ = [buf contents];
        out.nbytes_ = alloc_size;
        return out;
    }
}

GpuBuffer MetalRuntime::alloc_with_data(const void* data, size_t nbytes) {
    GpuBuffer buf = alloc(nbytes);
    if (nbytes > 0 && data) {
        std::memcpy(buf.contents(), data, nbytes);
    }
    return buf;
}

GpuBuffer MetalRuntime::wrap_mmap(const void* page_aligned_ptr, size_t file_size) {
    @autoreleasepool {
        size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        size_t aligned_len = (file_size + page - 1) & ~(page - 1);
        id<MTLBuffer> buf = nil;
        if (aligned_len <= [impl_->device maxBufferLength]) {
            buf = [impl_->device newBufferWithBytesNoCopy:const_cast<void*>(page_aligned_ptr)
                                                   length:aligned_len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        }
        if (!buf) {
            // Fallback: copy if OS refused no-copy wrap (e.g. small edge case).
            return alloc_with_data(page_aligned_ptr, file_size);
        }
        GpuBuffer out;
        out.mtl_buf_ = (void*)CFBridgingRetain(buf);
        out.contents_ = [buf contents];
        out.nbytes_ = aligned_len;
        return out;
    }
}

void MetalRuntime::begin_batch() {
    @autoreleasepool {
        if (impl_->cmd_buf) {
            throw std::runtime_error("Nested begin_batch() not supported");
        }
        impl_->cmd_buf = [impl_->queue commandBufferWithUnretainedReferences];
        impl_->compute_enc = nil;
        impl_->bound_pso = nil;
    }
}

void MetalRuntime::dispatch(const char* kernel_name,
                            Dim3 grid_groups,
                            Dim3 tg_threads,
                            const GpuSlice* buffers,
                            size_t num_buffers,
                            const void* bytes_arg,
                            size_t bytes_len,
                            uint32_t bytes_index) {
    if (grid_groups.x == 0 || grid_groups.y == 0 || grid_groups.z == 0) return;
    impl_->ensure_compute_encoder();
    impl_->bind_pipeline(kernel_name);
    for (size_t i = 0; i < num_buffers; ++i) {
        if (buffers[i].mtl_buf) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffers[i].mtl_buf;
            [impl_->compute_enc setBuffer:b offset:buffers[i].offset atIndex:i];
        }
    }
    if (bytes_arg && bytes_len > 0) {
        [impl_->compute_enc setBytes:bytes_arg length:bytes_len atIndex:bytes_index];
    }
    [impl_->compute_enc dispatchThreadgroups:MTLSizeMake(grid_groups.x, grid_groups.y, grid_groups.z)
                       threadsPerThreadgroup:MTLSizeMake(tg_threads.x, tg_threads.y, tg_threads.z)];
}

void MetalRuntime::dispatch_threads(const char* kernel_name,
                                    Dim3 grid_threads,
                                    Dim3 tg_threads,
                                    const GpuSlice* buffers,
                                    size_t num_buffers,
                                    const void* bytes_arg,
                                    size_t bytes_len,
                                    uint32_t bytes_index) {
    if (grid_threads.x == 0 || grid_threads.y == 0 || grid_threads.z == 0) return;
    impl_->ensure_compute_encoder();
    impl_->bind_pipeline(kernel_name);
    for (size_t i = 0; i < num_buffers; ++i) {
        if (buffers[i].mtl_buf) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffers[i].mtl_buf;
            [impl_->compute_enc setBuffer:b offset:buffers[i].offset atIndex:i];
        }
    }
    if (bytes_arg && bytes_len > 0) {
        [impl_->compute_enc setBytes:bytes_arg length:bytes_len atIndex:bytes_index];
    }
    [impl_->compute_enc dispatchThreads:MTLSizeMake(grid_threads.x, grid_threads.y, grid_threads.z)
                  threadsPerThreadgroup:MTLSizeMake(tg_threads.x, tg_threads.y, tg_threads.z)];
}

void MetalRuntime::dispatch_indirect(const char* kernel_name,
                                     GpuSlice indirect_buf,
                                     Dim3 tg_threads,
                                     const GpuSlice* buffers,
                                     size_t num_buffers,
                                     const void* bytes_arg,
                                     size_t bytes_len,
                                     uint32_t bytes_index) {
    if (!indirect_buf.valid()) return;
    impl_->ensure_compute_encoder();
    impl_->bind_pipeline(kernel_name);
    for (size_t i = 0; i < num_buffers; ++i) {
        if (buffers[i].mtl_buf) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)buffers[i].mtl_buf;
            [impl_->compute_enc setBuffer:b offset:buffers[i].offset atIndex:i];
        }
    }
    if (bytes_arg && bytes_len > 0) {
        [impl_->compute_enc setBytes:bytes_arg length:bytes_len atIndex:bytes_index];
    }
    id<MTLBuffer> ibuf = (__bridge id<MTLBuffer>)indirect_buf.mtl_buf;
    [impl_->compute_enc dispatchThreadgroupsWithIndirectBuffer:ibuf
                                         indirectBufferOffset:indirect_buf.offset
                                        threadsPerThreadgroup:MTLSizeMake(tg_threads.x, tg_threads.y, tg_threads.z)];
}

void MetalRuntime::barrier() {
    if (impl_->compute_enc) {
        [impl_->compute_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void MetalRuntime::copy_buffer(GpuSlice src, GpuSlice dst, size_t nbytes) {
    if (nbytes == 0) return;
    // Stay inside the active compute encoder when possible to avoid compute->blit pipeline drains.
    if (impl_->compute_enc && (nbytes & 3u) == 0u && nbytes <= (16ULL << 20)) {
        uint32_t count = static_cast<uint32_t>(nbytes >> 2);
        GpuSlice bufs[2] = {src, dst};
        dispatch_threads("copy_f32", Dim3{count, 1u, 1u}, Dim3{std::min(256u, count), 1u, 1u},
                         bufs, 2, &count, sizeof(count), 2);
        return;
    }
    impl_->flush_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [impl_->cmd_buf blitCommandEncoder];
    [blit copyFromBuffer:(__bridge id<MTLBuffer>)src.mtl_buf
            sourceOffset:src.offset
                toBuffer:(__bridge id<MTLBuffer>)dst.mtl_buf
       destinationOffset:dst.offset
                    size:nbytes];
    [blit endEncoding];
}

void MetalRuntime::zero_buffer(GpuSlice dst, size_t nbytes) {
    if (nbytes == 0) return;
    impl_->flush_compute_encoder();
    id<MTLBlitCommandEncoder> blit = [impl_->cmd_buf blitCommandEncoder];
    [blit fillBuffer:(__bridge id<MTLBuffer>)dst.mtl_buf
               range:NSMakeRange(dst.offset, nbytes)
               value:0];
    [blit endEncoding];
}

void MetalRuntime::end_batch_async() {
    @autoreleasepool {
        if (!impl_->cmd_buf) return;
        if (impl_->pending_async_cb) {
            [impl_->pending_async_cb waitUntilCompleted];
            if ([impl_->pending_async_cb status] == MTLCommandBufferStatusError) {
                NSError* err = [impl_->pending_async_cb error];
                impl_->pending_async_cb = nil;
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU error";
                throw std::runtime_error("Metal async execution error: " + msg);
            }
            impl_->pending_async_cb = nil;
        }
        impl_->flush_compute_encoder();
        id<MTLCommandBuffer> cb = impl_->cmd_buf;
        impl_->cmd_buf = nil;
        [cb commit];
        impl_->pending_async_cb = cb;
    }
}

void MetalRuntime::end_batch_and_wait() {
    @autoreleasepool {
        if (!impl_->cmd_buf) {
            if (impl_->pending_async_cb) {
                [impl_->pending_async_cb waitUntilCompleted];
                if ([impl_->pending_async_cb status] == MTLCommandBufferStatusError) {
                    NSError* err = [impl_->pending_async_cb error];
                    impl_->pending_async_cb = nil;
                    std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU error";
                    throw std::runtime_error("Metal async execution error: " + msg);
                }
                impl_->pending_async_cb = nil;
            }
            return;
        }
        impl_->flush_compute_encoder();
        id<MTLCommandBuffer> cb = impl_->cmd_buf;
        impl_->cmd_buf = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if (impl_->pending_async_cb) {
            if ([impl_->pending_async_cb status] == MTLCommandBufferStatusError) {
                NSError* err = [impl_->pending_async_cb error];
                impl_->pending_async_cb = nil;
                std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU error";
                throw std::runtime_error("Metal async execution error: " + msg);
            }
            impl_->pending_async_cb = nil;
        }
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* err = [cb error];
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU error";
            throw std::runtime_error("Metal execution error: " + msg);
        }
    }
}

void* MetalRuntime::raw_ptr(GpuSlice s) {
    if (!s.mtl_buf) return nullptr;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)s.mtl_buf;
    return static_cast<uint8_t*>([b contents]) + s.offset;
}

} // namespace q4
