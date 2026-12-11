#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unistd.h>

namespace q4 {

namespace {

// Must stay layout-identical to structs in src/kernels.metal!
struct EmbedParams {
    uint32_t T, D, hc_count, bits, group_size, weight_dt, scale_dt, packed_cols;
};
struct LinearParams {
    uint32_t T, K, N, bits, group_size, weight_dt, scale_dt, packed_cols, row_offset, gs_shift;
};
struct MoeRouterParams {
    uint32_t T, E, top_k, norm_topk_prob;
};
struct MoeGroupParams {
    uint32_t T, E, top_k, tile_max, mma_min, mma_tile_max;
    uint32_t s_grid_x_gu4, s_grid_x_gu_sep, s_grid_x_down;
    uint32_t m_grid_x_gu4, m_grid_x_gu_sep, m_grid_x_down;
    uint32_t a_grid_x_gu4, a_grid_x_gu_sep, a_grid_x_down;
};
struct MoeLinearParams {
    uint32_t T, top_k, K, N, bits, group_size, weight_dt, scale_dt, packed_cols, x_per_expert, gs_shift, use_tk_map;
};
struct MoeReduceParams {
    uint32_t T, top_k, D;
};
struct RmsNormParams {
    uint32_t rows, dim, weight_mod;
    float eps;
};
struct HcParams {
    uint32_t T, hc_count, D, hc_lowrank;
};
struct PleGateParams {
    uint32_t T, hc_count, D;
};
struct Conv1dParams {
    uint32_t T, C, K, dilation, state_len, apply_silu;
};
struct GdnPrepParams {
    uint32_t T, Hk, Hv, Dk, Dv;
};
struct GdnRecurParams {
    uint32_t T, Hk, Hv, Dk, Dv, mode, state_bf16;
};
struct GdnChunkParams {
    uint32_t T, num_chunks, Hk, Hv, Dv, state_bf16;
};
struct GdnNormGateParams {
    uint32_t T, Hv, Dv;
    float eps;
    uint32_t use_sigmoid;
};
struct QsaPrepParams {
    uint32_t T, past_len, max_seq, Hq, Hkv, head_dim, rotary_dim;
    float rope_theta, eps;
    uint32_t kv_dtype;
};
struct IndexerPrepParams {
    uint32_t T, past_len, n_heads, head_dim, rotary_dim;
    float rope_theta, eps;
    uint32_t kv_is_bf16;
};
struct IndexerPoolParams {
    uint32_t start_block, num_blocks, compress_ratio, head_dim, rotary_dim;
    float rope_theta, eps;
    uint32_t kv_is_bf16;
};
struct IndexerScoreParams {
    uint32_t T, past_len, n_heads, head_dim, max_complete_blocks, compress_ratio, block_topk, kv_is_bf16;
};
struct QsaAttnParams {
    uint32_t T, past_len, max_seq, Hq, Hkv, head_dim, compress_ratio, block_topk;
    float scale;
    uint32_t kv_dtype, num_splits;
};
struct MtpFuseParams {
    uint32_t T, hc_count, D;
};

uint32_t dtype_to_metal_code(DType dt) {
    if (dt == DType::F32) return 0;
    if (dt == DType::F16) return 1;
    if (dt == DType::BF16) return 2;
    throw std::runtime_error("Unsupported float dtype in Metal kernel");
}

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

uint64_t compute_config_hash(const Qwen4Config& c) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(c.hidden_size));
    mix(static_cast<uint64_t>(c.num_hidden_layers));
    mix(static_cast<uint64_t>(c.vocab_size));
    mix(static_cast<uint64_t>(c.hc_count));
    mix(static_cast<uint64_t>(c.num_experts));
    mix(static_cast<uint64_t>(c.num_attention_heads));
    mix(static_cast<uint64_t>(c.linear_num_value_heads));
    mix(static_cast<uint64_t>(c.head_dim));
    return h;
}

} // namespace

Qwen4Model::Qwen4Model(MetalRuntime& rt) : rt_(rt) {}

GpuSlice Qwen4Model::slice_for_tensor(const TensorMeta& meta) {
    resident_bytes_ += meta.nbytes;
    // Small tensors (< 64 KB) or 2-byte misaligned offsets: compact copy avoids tiny vm_map entries.
    if ((meta.file_offset & 3ULL) != 0ULL || meta.nbytes < 65536ULL) {
        GpuBuffer aligned = rt_.alloc_with_data(store_.data_ptr(meta), meta.nbytes);
        GpuSlice s = aligned.slice(0, meta.nbytes);
        owned_weight_bufs_.push_back(std::move(aligned));
        return s;
    }
    // Sub-shard page-aligned zero-copy MTLBuffer wrap: ensures IOGPU never wires unused PLE, Vision,
    // or SSD-offloaded MoE pages that happen to share a 5 GB .safetensors shard file!
    size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    size_t page_lo = (static_cast<size_t>(meta.file_offset) / page) * page;
    size_t inner_off = static_cast<size_t>(meta.file_offset) - page_lo;
    const auto& mf = store_.mapped_file(meta.file_idx);
    const uint8_t* ptr = static_cast<const uint8_t*>(mf.base) + page_lo;
    GpuBuffer sub = rt_.wrap_mmap(ptr, inner_off + static_cast<size_t>(meta.nbytes));
    GpuSlice s = sub.slice(inner_off, meta.nbytes);
    owned_weight_bufs_.push_back(std::move(sub));
    return s;
}

GpuBuffer Qwen4Model::load_norm_gamma(const std::string& key, bool zero_centered) {
    const TensorMeta& m = store_.require(key);
    auto v = store_.read_as_f32(m);
    if (zero_centered && !ones_centered_norm_) {
        for (float& x : v) x += 1.0f;
    }
    resident_bytes_ += v.size() * sizeof(float);
    return rt_.alloc_with_data(v.data(), v.size() * sizeof(float));
}

GpuBuffer Qwen4Model::load_conv1d_weight(const std::string& key) {
    const TensorMeta& m = store_.require(key);
    auto v = store_.read_as_f32(m);
    resident_bytes_ += v.size() * sizeof(float);
    return rt_.alloc_with_data(v.data(), v.size() * sizeof(float));
}

GpuBuffer Qwen4Model::load_f32_vec(const std::string& key) {
    const TensorMeta& m = store_.require(key);
    auto v = store_.read_as_f32(m);
    resident_bytes_ += v.size() * sizeof(float);
    return rt_.alloc_with_data(v.data(), v.size() * sizeof(float));
}

LinearWeight Qwen4Model::load_linear(const std::string& prefix, uint32_t expected_in, uint32_t row_offset) {
    const TensorMeta& w = store_.require(prefix + ".weight");
    const TensorMeta* sc = store_.find(prefix + ".scales");
    const TensorMeta* bi = store_.find(prefix + ".biases");

    LinearWeight lw;
    lw.weight = slice_for_tensor(w);
    lw.out_features = static_cast<uint32_t>(w.shape[0]);
    lw.row_offset = row_offset;

    if (sc && bi) {
        lw.scales = slice_for_tensor(*sc);
        lw.biases = slice_for_tensor(*bi);
        lw.scale_dt = dtype_to_metal_code(sc->dtype);
        lw.packed_cols = static_cast<uint32_t>(w.shape[1]);
        uint32_t num_groups = static_cast<uint32_t>(sc->shape[1]);
        if (expected_in > 0) {
            lw.in_features = expected_in;
            lw.group_size = expected_in / num_groups;
            lw.bits = (lw.packed_cols * 32u) / expected_in;
        } else {
            QuantSpec qs = cfg_.quant_for(prefix);
            lw.group_size = static_cast<uint32_t>(qs.group_size > 0 ? qs.group_size : 64);
            lw.in_features = num_groups * lw.group_size;
            lw.bits = (lw.packed_cols * 32u) / lw.in_features;
        }
    } else {
        lw.bits = 0;
        lw.in_features = static_cast<uint32_t>(w.shape[1]);
        lw.weight_dt = dtype_to_metal_code(w.dtype);
    }
    return lw;
}

LinearWeight Qwen4Model::load_moe_linear(const std::string& prefix) {
    const TensorMeta& w = store_.require(prefix + ".weight");
    const TensorMeta* sc = store_.find(prefix + ".scales");
    const TensorMeta* bi = store_.find(prefix + ".biases");

    LinearWeight lw;
    lw.weight = slice_for_tensor(w);
    lw.num_experts = static_cast<uint32_t>(w.shape[0]);
    lw.out_features = static_cast<uint32_t>(w.shape[1]);

    if (sc && bi) {
        lw.scales = slice_for_tensor(*sc);
        lw.biases = slice_for_tensor(*bi);
        lw.scale_dt = dtype_to_metal_code(sc->dtype);
        lw.packed_cols = static_cast<uint32_t>(w.shape[2]);
        uint32_t num_groups = static_cast<uint32_t>(sc->shape[2]);
        bool is_down = (prefix.find("down_proj") != std::string::npos);
        uint32_t expected_in = is_down ? static_cast<uint32_t>(cfg_.moe_intermediate_size)
                                       : static_cast<uint32_t>(cfg_.hidden_size);
        lw.in_features = expected_in;
        lw.group_size = expected_in / num_groups;
        lw.bits = (lw.packed_cols * 32u) / expected_in;
    } else {
        lw.bits = 0;
        lw.in_features = static_cast<uint32_t>(w.shape[2]);
        lw.weight_dt = dtype_to_metal_code(w.dtype);
    }
    return lw;
}

HyperConnWeights Qwen4Model::load_hc(const std::string& prefix, bool has_inject) {
    HyperConnWeights hc;
    hc.has_inject = has_inject;
    uint32_t hc_dim = static_cast<uint32_t>(cfg_.hc_count * cfg_.hidden_size);
    hc.hc_norm_gamma = load_norm_gamma(prefix + ".hc_norm.weight", true);
    hc.down = load_linear(prefix + ".input_mix_weight_down", hc_dim, 0);
    hc.up = load_linear(prefix + ".input_mix_weight_up", static_cast<uint32_t>(cfg_.hc_lowrank), 0);

    if (has_inject) {
        if (store_.has(prefix + ".block_inject_weight.weight")) {
            hc.inject = load_linear(prefix + ".block_inject_weight", hc_dim, 0);
        } else if (hc.down.out_features >= static_cast<uint32_t>(cfg_.hc_lowrank + cfg_.hc_count)) {
            // mlx-lm stacks block_inject_weight immediately after input_mix_weight_down rows!
            hc.inject = hc.down;
            hc.inject.row_offset = static_cast<uint32_t>(cfg_.hc_lowrank);
            hc.inject.out_features = static_cast<uint32_t>(cfg_.hc_count);
            hc.down.out_features = static_cast<uint32_t>(cfg_.hc_lowrank);
        } else {
            throw std::runtime_error("Missing block_inject_weight for " + prefix);
        }
    }
    return hc;
}

LinearWeight Qwen4Model::inspect_moe_linear_meta(const std::string& prefix,
                                                 SsdMoeProjMeta& ssd_meta,
                                                 size_t& out_bytes) const {
    const TensorMeta& w = store_.require(prefix + ".weight");
    const TensorMeta* sc = store_.find(prefix + ".scales");
    const TensorMeta* bi = store_.find(prefix + ".biases");

    LinearWeight lw;
    lw.num_experts = static_cast<uint32_t>(w.shape[0]);
    lw.out_features = static_cast<uint32_t>(w.shape[1]);

    ssd_meta = {};
    ssd_meta.w_fd = store_.nocache_file_fd(w);
    ssd_meta.w_offset = w.file_offset;
    ssd_meta.w_expert_bytes = static_cast<size_t>(w.nbytes / lw.num_experts);
    out_bytes = static_cast<size_t>(w.nbytes);

    if (sc && bi) {
        lw.scale_dt = dtype_to_metal_code(sc->dtype);
        lw.packed_cols = static_cast<uint32_t>(w.shape[2]);
        uint32_t num_groups = static_cast<uint32_t>(sc->shape[2]);
        bool is_down = (prefix.find("down_proj") != std::string::npos);
        uint32_t expected_in = is_down ? static_cast<uint32_t>(cfg_.moe_intermediate_size)
                                       : static_cast<uint32_t>(cfg_.hidden_size);
        lw.in_features = expected_in;
        lw.group_size = expected_in / num_groups;
        lw.bits = (lw.packed_cols * 32u) / expected_in;

        ssd_meta.s_fd = store_.nocache_file_fd(*sc);
        ssd_meta.s_offset = sc->file_offset;
        ssd_meta.s_expert_bytes = static_cast<size_t>(sc->nbytes / lw.num_experts);
        ssd_meta.b_fd = store_.nocache_file_fd(*bi);
        ssd_meta.b_offset = bi->file_offset;
        ssd_meta.b_expert_bytes = static_cast<size_t>(bi->nbytes / lw.num_experts);
        out_bytes += static_cast<size_t>(sc->nbytes + bi->nbytes);
    } else {
        lw.bits = 0;
        lw.in_features = static_cast<uint32_t>(w.shape[2]);
        lw.weight_dt = dtype_to_metal_code(w.dtype);
    }
    return lw;
}

void Qwen4Model::load_moe_non_switch(const std::string& prefix, MoeWeights& m) {
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t S = static_cast<uint32_t>(cfg_.shared_expert_intermediate_size);
    m.router_gate = load_linear(prefix + ".gate", D);
    m.shared_gate = load_linear(prefix + ".shared_expert.gate_proj", D);
    m.shared_up = load_linear(prefix + ".shared_expert.up_proj", D);
    m.shared_down = load_linear(prefix + ".shared_expert.down_proj", S);
    m.shared_expert_gate = load_linear(prefix + ".shared_expert_gate", D);
}

void Qwen4Model::bind_moe_switch_ssd(const std::string& prefix, MoeWeights& m) {
    size_t dummy = 0;
    m.ssd_offload = true;
    m.switch_gate = inspect_moe_linear_meta(prefix + ".switch_mlp.gate_proj", m.ssd_gate, dummy);
    m.switch_up = inspect_moe_linear_meta(prefix + ".switch_mlp.up_proj", m.ssd_up, dummy);
    m.switch_down = inspect_moe_linear_meta(prefix + ".switch_mlp.down_proj", m.ssd_down, dummy);

    auto evict_proj = [&](const std::string& p) {
        store_.advise_dontneed(store_.require(p + ".weight"));
        if (const auto* sc = store_.find(p + ".scales")) store_.advise_dontneed(*sc);
        if (const auto* bi = store_.find(p + ".biases")) store_.advise_dontneed(*bi);
    };
    evict_proj(prefix + ".switch_mlp.gate_proj");
    evict_proj(prefix + ".switch_mlp.up_proj");
    evict_proj(prefix + ".switch_mlp.down_proj");

    max_ssd_experts_ = std::max(max_ssd_experts_, m.switch_gate.num_experts);
}

void Qwen4Model::try_fuse_gdn_zba(GdnWeights& g, const std::string* z_prefix,
                                  const std::string* b_prefix, const std::string* a_prefix) {
    const auto& lz = g.in_proj_z;
    const auto& lb = g.in_proj_b;
    const auto& la = g.in_proj_a;
    if (lz.bits == 0u || lz.num_experts > 0u || lz.row_offset != 0u ||
        lb.row_offset != 0u || la.row_offset != 0u ||
        lz.bits != lb.bits || lz.bits != la.bits ||
        lz.group_size != lb.group_size || lz.group_size != la.group_size ||
        lz.in_features != lb.in_features || lz.in_features != la.in_features ||
        lz.packed_cols != lb.packed_cols || lz.packed_cols != la.packed_cols ||
        lz.scale_dt != lb.scale_dt || lz.scale_dt != la.scale_dt) {
        return;
    }

    size_t scale_elem = (lz.scale_dt == 0u) ? 4u : 2u;
    size_t w_row_b = static_cast<size_t>(lz.packed_cols) * 4u;
    size_t sb_row_b = static_cast<size_t>(lz.in_features / lz.group_size) * scale_elem;
    uint32_t tot_rows = lz.out_features + lb.out_features + la.out_features;

    GpuBuffer wb = rt_.alloc(static_cast<size_t>(tot_rows) * w_row_b);
    GpuBuffer sb = rt_.alloc(static_cast<size_t>(tot_rows) * sb_row_b);
    GpuBuffer bb = rt_.alloc(static_cast<size_t>(tot_rows) * sb_row_b);

    auto copy_part = [&](const LinearWeight& src, uint32_t dst_row_off) {
        size_t nr = src.out_features;
        std::memcpy(static_cast<uint8_t*>(wb.contents()) + static_cast<size_t>(dst_row_off) * w_row_b,
                    MetalRuntime::raw_ptr(src.weight), nr * w_row_b);
        std::memcpy(static_cast<uint8_t*>(sb.contents()) + static_cast<size_t>(dst_row_off) * sb_row_b,
                    MetalRuntime::raw_ptr(src.scales), nr * sb_row_b);
        std::memcpy(static_cast<uint8_t*>(bb.contents()) + static_cast<size_t>(dst_row_off) * sb_row_b,
                    MetalRuntime::raw_ptr(src.biases), nr * sb_row_b);
    };
    copy_part(lz, 0u);
    copy_part(lb, lz.out_features);
    copy_part(la, lz.out_features + lb.out_features);

    LinearWeight fused = lz;
    fused.out_features = tot_rows;
    fused.weight = wb.slice();
    fused.scales = sb.slice();
    fused.biases = bb.slice();
    owned_weight_bufs_.push_back(std::move(wb));
    owned_weight_bufs_.push_back(std::move(sb));
    owned_weight_bufs_.push_back(std::move(bb));

    g.in_proj_zba = fused;
    g.has_fused_zba = true;
    g.in_proj_z = {};
    g.in_proj_b = {};
    g.in_proj_a = {};

    if (z_prefix && b_prefix && a_prefix) {
        auto evict_lin = [&](const std::string& p) {
            store_.advise_dontneed(store_.require(p + ".weight"));
            if (const auto* sc = store_.find(p + ".scales")) store_.advise_dontneed(*sc);
            if (const auto* bi = store_.find(p + ".biases")) store_.advise_dontneed(*bi);
        };
        evict_lin(*z_prefix);
        evict_lin(*b_prefix);
        evict_lin(*a_prefix);
    }
}

MoeWeights Qwen4Model::load_moe(const std::string& prefix, int /*num_experts*/) {
    MoeWeights m;
    load_moe_non_switch(prefix, m);
    m.switch_gate = load_moe_linear(prefix + ".switch_mlp.gate_proj");
    m.switch_up = load_moe_linear(prefix + ".switch_mlp.up_proj");
    m.switch_down = load_moe_linear(prefix + ".switch_mlp.down_proj");
    return m;
}

GdnWeights Qwen4Model::load_gdn(const std::string& prefix) {
    GdnWeights g;
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t V = static_cast<uint32_t>(cfg_.gdn_value_dim());
    g.in_proj_qkv = load_linear(prefix + ".in_proj_qkv", D);
    size_t prev_mapped = mapped_file_bufs_.size();
    std::string zp = prefix + ".in_proj_z";
    std::string bp = prefix + ".in_proj_b";
    std::string ap = prefix + ".in_proj_a";
    g.in_proj_z = load_linear(zp, D);
    g.in_proj_b = load_linear(bp, D);
    g.in_proj_a = load_linear(ap, D);
    try_fuse_gdn_zba(g, &zp, &bp, &ap);
    if (g.has_fused_zba) {
        mapped_file_bufs_.resize(prev_mapped);
    }
    g.out_proj = load_linear(prefix + ".out_proj", V);
    g.conv1d_w = load_conv1d_weight(prefix + ".conv1d.weight");
    g.A_log = load_f32_vec(prefix + ".A_log");
    g.dt_bias = load_f32_vec(prefix + ".dt_bias");
    // Qwen4ExpRMSNormGated is ALWAYS 1-centered!
    g.norm_w = load_norm_gamma(prefix + ".norm.weight", false);
    return g;
}

QsaWeights Qwen4Model::load_qsa(const std::string& prefix) {
    QsaWeights q;
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t Q_out = static_cast<uint32_t>(cfg_.num_attention_heads * cfg_.head_dim);
    q.q_proj = load_linear(prefix + ".q_proj", D);
    q.k_proj = load_linear(prefix + ".k_proj", D);
    q.v_proj = load_linear(prefix + ".v_proj", D);
    q.o_proj = load_linear(prefix + ".o_proj", Q_out);
    q.q_norm_gamma = load_norm_gamma(prefix + ".q_norm.weight", true);
    q.k_norm_gamma = load_norm_gamma(prefix + ".k_norm.weight", true);

    q.idx_qk_proj = load_linear(prefix + ".indexer.index_qk_proj", D);
    q.idx_q_norm_gamma = load_norm_gamma(prefix + ".indexer.q_layernorm.weight", true);
    q.idx_k_norm_gamma = load_norm_gamma(prefix + ".indexer.k_layernorm.weight", true);
    return q;
}

void Qwen4Model::load_ple(int layer_idx, int ple_idx, PleWeights& out, const ModelLoadOptions& opts) {
    std::string prefix = "language_model.model.layers." + std::to_string(layer_idx) + ".ple";
    out.ple_index = ple_idx;
    out.table = std::make_unique<PleSsdTable>();
    out.table->init(cfg_, store_, layer_idx, ple_idx, opts.ple_ssd_offload, opts.ple_cache_mb);

    uint32_t P = static_cast<uint32_t>(cfg_.ple_embed_dim);
    out.key_proj = load_linear(prefix + ".key_proj", P);
    out.value_proj = load_linear(prefix + ".value_proj", P);
    if (out.key_proj.out_features != static_cast<uint32_t>(cfg_.hc_count * cfg_.hidden_size) ||
        out.value_proj.out_features != static_cast<uint32_t>(cfg_.hidden_size)) {
        throw std::runtime_error("Unexpected PLE projection shape at " + prefix);
    }
    out.norm_key_gamma = load_norm_gamma(prefix + ".norm_key.weight", true);
    out.norm_query_gamma = load_norm_gamma(prefix + ".norm_query.weight", true);
    out.norm_conv_gamma = load_norm_gamma(prefix + ".norm_conv.weight", true);
    out.conv1d_w = load_conv1d_weight(prefix + ".conv1d.weight");
}

void Qwen4Model::load(const std::string& model_dir, const ModelLoadOptions& opts) {
    cfg_ = Qwen4Config::load_from_dir(model_dir);
    config_hash_ = compute_config_hash(cfg_);
    kv_dtype_ = opts.kv_dtype;
    gdn_bf16_ = opts.gdn_bf16;
    max_seq_default_ = opts.max_seq_len;
    max_chunk_tokens_ = opts.max_chunk_tokens;
    resident_bytes_ = 0;
    moe_streamer_.reset();
    ssd_gpu_pools_.clear();
    num_moe_ssd_layers_ = 0;
    effective_cmd_layers_ = 0;
    max_ssd_experts_ = 0;
    sc_ = Scratch{};

    store_.open_dir(model_dir);
    mapped_file_bufs_.clear();
    owned_weight_bufs_.clear();

    // Evict unused multimodal vision tensors (and MTP tensors if !opts.load_mtp) immediately on 16GB Macs.
    for (const auto& [k, meta] : store_.tensors()) {
        if (k.find("vision") != std::string::npos || k.find("visual") != std::string::npos ||
            (!opts.load_mtp && k.rfind("mtp.", 0) == 0)) {
            store_.advise_dontneed(meta);
        }
    }

    ones_centered_norm_ = store_.detect_ones_centered_rmsnorm(cfg_.num_hidden_layers);

    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    embed_tokens_ = load_linear("language_model.model.embed_tokens", D);
    if (cfg_.tie_word_embeddings || !store_.has("language_model.lm_head.weight")) {
        lm_head_ = embed_tokens_;
    } else {
        lm_head_ = load_linear("language_model.lm_head", D);
    }

    // Pass 1: Load all always-active dense skeleton weights (HC, GDN, QSA, PLE projections, router, shared expert).
    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    std::vector<size_t> layer_switch_bytes(static_cast<size_t>(cfg_.num_hidden_layers), 0);
    size_t total_switch_bytes = 0;

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& L = layers_[i];
        std::string lp = "language_model.model.layers." + std::to_string(i);
        L.is_linear = cfg_.is_linear_layer[i];
        L.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
        L.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);
        if (L.is_linear) {
            L.gdn = load_gdn(lp + ".linear_attn");
        } else {
            L.qsa = load_qsa(lp + ".self_attn");
        }
        load_moe_non_switch(lp + ".mlp", L.moe);
        int ple_idx = cfg_.ple_index_for_layer(i);
        if (ple_idx >= 0) {
            L.has_ple = true;
            load_ple(i, ple_idx, L.ple, opts);
        }
        SsdMoeProjMeta dg, du, dd;
        size_t bg = 0, bu = 0, bd = 0;
        inspect_moe_linear_meta(lp + ".mlp.switch_mlp.gate_proj", dg, bg);
        inspect_moe_linear_meta(lp + ".mlp.switch_mlp.up_proj", du, bu);
        inspect_moe_linear_meta(lp + ".mlp.switch_mlp.down_proj", dd, bd);
        layer_switch_bytes[static_cast<size_t>(i)] = bg + bu + bd;
        total_switch_bytes += bg + bu + bd;
    }

    final_mixer_ = load_hc("language_model.model.hyper_connection_mixer", false);

    // Optional Lightning MTP module (kept 100% RAM-resident so multi-step GPU draft chaining has 0 SSD reads!)
    mtp_.loaded = false;
    if (opts.load_mtp && store_.has("mtp.fc_embedding.weight") && store_.has("mtp.layers.0.self_attn.q_proj.weight")) {
        mtp_.pre_fc_norm_embed_gamma = load_norm_gamma("mtp.pre_fc_norm_embedding.weight", true);
        mtp_.pre_fc_norm_hidden_gamma = load_norm_gamma("mtp.pre_fc_norm_hidden.weight", true);
        mtp_.fc_embedding = load_linear("mtp.fc_embedding", D);
        mtp_.fc_hidden = load_linear("mtp.fc_hidden", D);
        mtp_.layer.is_linear = false;
        mtp_.layer.has_ple = false;
        mtp_.layer.attn_hc = load_hc("mtp.layers.0.attn_hyper_connection", true);
        mtp_.layer.mlp_hc = load_hc("mtp.layers.0.mlp_hyper_connection", true);
        mtp_.layer.qsa = load_qsa("mtp.layers.0.self_attn");
        int mtp_exp = cfg_.mtp_num_experts > 0 ? cfg_.mtp_num_experts : cfg_.num_experts;
        mtp_.layer.moe = load_moe("mtp.layers.0.mlp", mtp_exp);
        mtp_.mixer = load_hc("mtp.hyper_connection_mixer", false);
        mtp_.loaded = true;
    }

    // Pass 2: Partition backbone SwitchGLU MoE layers between Unified Memory (zero-copy Metal) and SSD streaming!
    int first_ssd_layer = cfg_.num_hidden_layers;
    if (opts.moe_ssd_layers >= 0) {
        int n_ssd = std::clamp(opts.moe_ssd_layers, 0, cfg_.num_hidden_layers);
        first_ssd_layer = cfg_.num_hidden_layers - n_ssd;
    } else {
        double budget_gib = opts.ram_budget_gb;
        if (budget_gib <= 0.0) {
            // Auto-detect 16GB / 18GB Macs (recommendedMaxWorkingSetSize <= 16 GiB): target 8.5 GiB safe budget
            // so the model coexists cleanly with macOS + IDE/agent without swap or cyclic page-cache thrashing!
            budget_gib = (rt_.recommended_working_set_bytes() <= (16ULL << 30)) ? 8.5 : 1e9;
        }
        size_t budget_bytes = (budget_gib >= 1e6)
                                  ? static_cast<size_t>(-1)
                                  : static_cast<size_t>(budget_gib * 1024.0 * 1024.0 * 1024.0);
        size_t base_reserve = ((opts.ple_ssd_offload ? opts.ple_cache_mb : 0ULL) << 20) + (384ULL << 20);
        if (resident_bytes_ + total_switch_bytes + base_reserve > budget_bytes) {
            size_t ssd_reserve = base_reserve + (opts.moe_cache_mb << 20) + (256ULL << 20);
            size_t cur = resident_bytes_ + ssd_reserve;
            first_ssd_layer = 0;
            for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
                size_t sw = layer_switch_bytes[static_cast<size_t>(i)];
                if (cur + sw <= budget_bytes) {
                    cur += sw;
                    first_ssd_layer = i + 1;
                } else {
                    break;
                }
            }
        }
    }

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& L = layers_[i];
        std::string mp = "language_model.model.layers." + std::to_string(i) + ".mlp";
        if (i < first_ssd_layer) {
            L.moe.switch_gate = load_moe_linear(mp + ".switch_mlp.gate_proj");
            L.moe.switch_up = load_moe_linear(mp + ".switch_mlp.up_proj");
            L.moe.switch_down = load_moe_linear(mp + ".switch_mlp.down_proj");
        } else {
            bind_moe_switch_ssd(mp, L.moe);
            ++num_moe_ssd_layers_;
        }
    }

    if (num_moe_ssd_layers_ > 0) {
        moe_streamer_ = std::make_unique<MoeExpertStreamer>(opts.moe_cache_mb);
        struct PoolSpec {
            size_t gw, gs, gb, uw, us, ub, dw, ds, db;
            std::vector<int> layer_ids;
            size_t expert_bytes() const { return gw + gs + gb + uw + us + ub + dw + ds + db; }
            bool matches(const MoeWeights& m) const {
                return gw == m.ssd_gate.w_expert_bytes && gs == m.ssd_gate.s_expert_bytes && gb == m.ssd_gate.b_expert_bytes &&
                       uw == m.ssd_up.w_expert_bytes && us == m.ssd_up.s_expert_bytes && ub == m.ssd_up.b_expert_bytes &&
                       dw == m.ssd_down.w_expert_bytes && ds == m.ssd_down.s_expert_bytes && db == m.ssd_down.b_expert_bytes;
            }
        };
        std::vector<PoolSpec> specs;
        size_t total_pool_weight = 0;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& m = layers_[i].moe;
            if (!m.ssd_offload) continue;
            int found = -1;
            for (size_t pi = 0; pi < specs.size(); ++pi) {
                if (specs[pi].matches(m)) { found = static_cast<int>(pi); break; }
            }
            if (found < 0) {
                found = static_cast<int>(specs.size());
                specs.push_back(PoolSpec{
                    m.ssd_gate.w_expert_bytes, m.ssd_gate.s_expert_bytes, m.ssd_gate.b_expert_bytes,
                    m.ssd_up.w_expert_bytes, m.ssd_up.s_expert_bytes, m.ssd_up.b_expert_bytes,
                    m.ssd_down.w_expert_bytes, m.ssd_down.s_expert_bytes, m.ssd_down.b_expert_bytes, {}});
            }
            specs[static_cast<size_t>(found)].layer_ids.push_back(i);
            total_pool_weight += specs[static_cast<size_t>(found)].expert_bytes();
        }

        const size_t total_cache_bytes = opts.moe_cache_mb * 1024ULL * 1024ULL;
        const bool enable_lru = (opts.moe_cache_mb > 0);
        const size_t min_slots = std::max<size_t>(16, max_ssd_experts_);
        ssd_gpu_pools_.resize(specs.size());
        for (size_t pi = 0; pi < specs.size(); ++pi) {
            const auto& sp = specs[pi];
            auto& pool = ssd_gpu_pools_[pi];
            pool.gw_b = sp.gw; pool.gs_b = sp.gs; pool.gb_b = sp.gb;
            pool.uw_b = sp.uw; pool.us_b = sp.us; pool.ub_b = sp.ub;
            pool.dw_b = sp.dw; pool.ds_b = sp.ds; pool.db_b = sp.db;

            size_t eb = std::max<size_t>(1, sp.expert_bytes());
            size_t group_w = sp.layer_ids.size() * sp.expert_bytes();
            size_t share_b = (total_pool_weight > 0)
                                 ? static_cast<size_t>((static_cast<double>(total_cache_bytes) * static_cast<double>(group_w)) /
                                                       static_cast<double>(total_pool_weight))
                                 : 0;
            pool.num_slots = enable_lru ? std::max(min_slots, share_b / eb) : min_slots;

            pool.gate_w = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.gw_b));
            pool.gate_s = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.gs_b));
            pool.gate_b = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.gb_b));
            pool.up_w   = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.uw_b));
            pool.up_s   = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.us_b));
            pool.up_b   = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.ub_b));
            pool.down_w = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.dw_b));
            pool.down_s = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.ds_b));
            pool.down_b = rt_.alloc(std::max<size_t>(16, pool.num_slots * pool.db_b));

            SsdGpuPoolView vw{};
            vw.gw = pool.gate_w.contents(); vw.gs = pool.gate_s.contents(); vw.gb = pool.gate_b.contents();
            vw.uw = pool.up_w.contents();   vw.us = pool.up_s.contents();   vw.ub = pool.up_b.contents();
            vw.dw = pool.down_w.contents(); vw.ds = pool.down_s.contents(); vw.db = pool.down_b.contents();
            vw.num_slots = pool.num_slots;
            vw.enable_lru = enable_lru;
            pool.streamer_pool_id = moe_streamer_->add_gpu_pool(cfg_.num_hidden_layers, max_ssd_experts_, vw);
            for (int lid : sp.layer_ids) {
                layers_[lid].moe.ssd_pool_id = static_cast<int>(pi);
            }
        }
    }

    if (opts.cmd_layers > 0) {
        effective_cmd_layers_ = opts.cmd_layers;
    } else if (resident_bytes_ > static_cast<size_t>(static_cast<double>(rt_.recommended_working_set_bytes()) * 0.72)) {
        // Auto-split Metal command buffers every 8 layers when resident weights approach IOGPU working set limit.
        effective_cmd_layers_ = 8;
    }

    ensure_scratch(max_chunk_tokens_, std::max(64, max_seq_default_ / cfg_.indexer_compress_ratio + 16));
}

void Qwen4Model::load_synthetic_benchmark(const Qwen4Config& cfg, int max_seq_len,
                                          KvCacheDType kv_dtype, bool gdn_bf16) {
    cfg_ = cfg;
    // Skip PLE in pure GPU compute/bandwidth benchmark so no 10GB disk table is needed.
    cfg_.ple_layer_ids.clear();
    config_hash_ = compute_config_hash(cfg_);
    kv_dtype_ = kv_dtype;
    gdn_bf16_ = gdn_bf16;
    max_seq_default_ = max_seq_len;
    max_chunk_tokens_ = 16;
    resident_bytes_ = 0;
    moe_streamer_.reset();
    ssd_gpu_pools_.clear();
    num_moe_ssd_layers_ = 0;
    effective_cmd_layers_ = 0;
    max_ssd_experts_ = 0;
    sc_ = Scratch{};

    mapped_file_bufs_.clear();
    owned_weight_bufs_.clear();
    store_.close();

    // Allocate compact shared quantized weight slabs to benchmark real 40-layer Qwen4-35B-A3B GPU speed
    // even on a 16GB Mac (cycles across realistic 4-bit/8-bit slabs to simulate full active bandwidth).
    auto make_quant_linear = [&](uint32_t out_f, uint32_t in_f, uint32_t bits, uint32_t gs,
                                 uint32_t experts = 0) -> LinearWeight {
        LinearWeight lw;
        lw.out_features = out_f;
        lw.in_features = in_f;
        lw.num_experts = experts;
        lw.bits = bits;
        lw.group_size = gs;
        lw.scale_dt = 2; // BF16
        lw.packed_cols = (in_f * bits) / 32u;
        size_t rows = (experts > 0 ? size_t(experts) : size_t(1)) * out_f;
        size_t w_bytes = rows * lw.packed_cols * 4u;
        size_t sb_bytes = rows * (in_f / gs) * 2u;

        GpuBuffer wb = rt_.alloc(w_bytes);
        GpuBuffer sb = rt_.alloc(sb_bytes);
        GpuBuffer bb = rt_.alloc(sb_bytes);
        // Fill deterministic small pattern so outputs stay finite (no NaN/Inf!).
        std::memset(wb.contents(), 0x77, w_bytes);
        uint16_t small_sc = f32_to_bf16(0.002f);
        uint16_t small_bi = f32_to_bf16(-0.015f);
        auto* sp = static_cast<uint16_t*>(sb.contents());
        auto* bp = static_cast<uint16_t*>(bb.contents());
        for (size_t i = 0; i < sb_bytes / 2; ++i) {
            sp[i] = small_sc;
            bp[i] = small_bi;
        }
        lw.weight = wb.slice();
        lw.scales = sb.slice();
        lw.biases = bb.slice();
        resident_bytes_ += w_bytes + 2 * sb_bytes;
        owned_weight_bufs_.push_back(std::move(wb));
        owned_weight_bufs_.push_back(std::move(sb));
        owned_weight_bufs_.push_back(std::move(bb));
        return lw;
    };

    auto make_ones_buf = [&](size_t n, float val = 1.0f) -> GpuBuffer {
        std::vector<float> v(n, val);
        return rt_.alloc_with_data(v.data(), n * sizeof(float));
    };

    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t HC_D = static_cast<uint32_t>(cfg_.hc_count * cfg_.hidden_size);
    uint32_t LR = static_cast<uint32_t>(cfg_.hc_lowrank);

    embed_tokens_ = make_quant_linear(static_cast<uint32_t>(cfg_.vocab_size), D, 4, 64);
    lm_head_ = make_quant_linear(static_cast<uint32_t>(cfg_.vocab_size), D, 4, 64);

    // Share one full 256-expert slab across GDN layers and one across QSA layers if RAM < 32GB,
    // so the benchmark runs cleanly on 16GB Macs while reading the EXACT same active bytes per token!
    bool compact_ram = rt_.recommended_working_set_bytes() < (28ULL << 30);
    LinearWeight shared_e_gate, shared_e_up, shared_e_down;
    if (compact_ram) {
        // Still allocates realistic multi-slab banks (4 independent 256-expert banks ≈ 1.4 GB)
        // to defeat L2/SLC cache reuse across layers!
        shared_e_gate = make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts);
        shared_e_up = make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts);
        shared_e_down = make_quant_linear(D, cfg_.moe_intermediate_size, 4, 64, cfg_.num_experts);
    }

    auto build_hc = [&](bool has_inj) {
        HyperConnWeights hc;
        hc.has_inject = has_inj;
        hc.hc_norm_gamma = make_ones_buf(HC_D, 1.0f);
        hc.down = make_quant_linear(LR, HC_D, 8, 64);
        hc.up = make_quant_linear(HC_D, LR, 8, 64);
        if (has_inj) hc.inject = make_quant_linear(cfg_.hc_count, HC_D, 8, 64);
        return hc;
    };

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.num_hidden_layers));
    // Allocate 4 distinct expert banks in compact_ram mode (~1.8 GB) so every layer misses SLC!
    std::vector<LinearWeight> bank_gate, bank_up, bank_down;
    if (compact_ram) {
        bank_gate.push_back(shared_e_gate);
        bank_up.push_back(shared_e_up);
        bank_down.push_back(shared_e_down);
        for (int b = 1; b < 4; ++b) {
            bank_gate.push_back(make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts));
            bank_up.push_back(make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts));
            bank_down.push_back(make_quant_linear(D, cfg_.moe_intermediate_size, 4, 64, cfg_.num_experts));
        }
    }

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& L = layers_[i];
        L.is_linear = cfg_.is_linear_layer[i];
        L.has_ple = false;
        L.attn_hc = build_hc(true);
        L.mlp_hc = build_hc(true);
        if (L.is_linear) {
            L.gdn.in_proj_qkv = make_quant_linear(cfg_.gdn_conv_dim(), D, 4, 64);
            L.gdn.in_proj_z = make_quant_linear(cfg_.gdn_value_dim(), D, 8, 64);
            L.gdn.in_proj_b = make_quant_linear(cfg_.linear_num_value_heads, D, 8, 64);
            L.gdn.in_proj_a = make_quant_linear(cfg_.linear_num_value_heads, D, 8, 64);
            try_fuse_gdn_zba(L.gdn);
            L.gdn.out_proj = make_quant_linear(D, cfg_.gdn_value_dim(), 8, 64);
            L.gdn.conv1d_w = make_ones_buf(size_t(cfg_.gdn_conv_dim()) * cfg_.linear_conv_kernel_dim, 0.25f);
            L.gdn.A_log = make_ones_buf(cfg_.linear_num_value_heads, -1.0f);
            L.gdn.dt_bias = make_ones_buf(cfg_.linear_num_value_heads, 0.1f);
            L.gdn.norm_w = make_ones_buf(cfg_.linear_value_head_dim, 1.0f);
        } else {
            L.qsa.q_proj = make_quant_linear(cfg_.num_attention_heads * cfg_.head_dim * 2, D, 4, 64);
            L.qsa.k_proj = make_quant_linear(cfg_.num_key_value_heads * cfg_.head_dim, D, 4, 64);
            L.qsa.v_proj = make_quant_linear(cfg_.num_key_value_heads * cfg_.head_dim, D, 4, 64);
            L.qsa.o_proj = make_quant_linear(D, cfg_.num_attention_heads * cfg_.head_dim, 8, 64);
            L.qsa.q_norm_gamma = make_ones_buf(cfg_.head_dim, 1.0f);
            L.qsa.k_norm_gamma = make_ones_buf(cfg_.head_dim, 1.0f);
            L.qsa.idx_qk_proj = make_quant_linear((cfg_.indexer_n_heads + 1) * cfg_.indexer_head_dim, D, 4, 64);
            L.qsa.idx_q_norm_gamma = make_ones_buf(cfg_.indexer_head_dim, 1.0f);
            L.qsa.idx_k_norm_gamma = make_ones_buf(cfg_.indexer_head_dim, 1.0f);
        }

        // Router gate is unquantized BF16 in oQ4e-mtp
        L.moe.router_gate = make_quant_linear(cfg_.num_experts, D, 8, 64);
        if (compact_ram) {
            L.moe.switch_gate = bank_gate[i % bank_gate.size()];
            L.moe.switch_up = bank_up[i % bank_up.size()];
            L.moe.switch_down = bank_down[i % bank_down.size()];
        } else {
            L.moe.switch_gate = make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts);
            L.moe.switch_up = make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts);
            L.moe.switch_down = make_quant_linear(D, cfg_.moe_intermediate_size, 4, 64, cfg_.num_experts);
        }
        L.moe.shared_gate = make_quant_linear(cfg_.shared_expert_intermediate_size, D, 8, 128);
        L.moe.shared_up = make_quant_linear(cfg_.shared_expert_intermediate_size, D, 8, 128);
        L.moe.shared_down = make_quant_linear(D, cfg_.shared_expert_intermediate_size, 8, 128);
        L.moe.shared_expert_gate = make_quant_linear(1, D, 8, 64);
    }

    final_mixer_ = build_hc(false);

    // Synthetic Lightning MTP head
    mtp_.pre_fc_norm_embed_gamma = make_ones_buf(D, 1.0f);
    mtp_.pre_fc_norm_hidden_gamma = make_ones_buf(HC_D, 1.0f);
    mtp_.fc_embedding = make_quant_linear(D, D, 8, 64);
    mtp_.fc_hidden = make_quant_linear(D, D, 8, 64);
    mtp_.layer.is_linear = false;
    mtp_.layer.attn_hc = build_hc(true);
    mtp_.layer.mlp_hc = build_hc(true);
    mtp_.layer.qsa.q_proj = make_quant_linear(cfg_.num_attention_heads * cfg_.head_dim * 2, D, 4, 64);
    mtp_.layer.qsa.k_proj = make_quant_linear(cfg_.num_key_value_heads * cfg_.head_dim, D, 4, 64);
    mtp_.layer.qsa.v_proj = make_quant_linear(cfg_.num_key_value_heads * cfg_.head_dim, D, 4, 64);
    mtp_.layer.qsa.o_proj = make_quant_linear(D, cfg_.num_attention_heads * cfg_.head_dim, 8, 64);
    mtp_.layer.qsa.q_norm_gamma = make_ones_buf(cfg_.head_dim, 1.0f);
    mtp_.layer.qsa.k_norm_gamma = make_ones_buf(cfg_.head_dim, 1.0f);
    mtp_.layer.qsa.idx_qk_proj = make_quant_linear((cfg_.indexer_n_heads + 1) * cfg_.indexer_head_dim, D, 4, 64);
    mtp_.layer.qsa.idx_q_norm_gamma = make_ones_buf(cfg_.indexer_head_dim, 1.0f);
    mtp_.layer.qsa.idx_k_norm_gamma = make_ones_buf(cfg_.indexer_head_dim, 1.0f);
    mtp_.layer.moe.router_gate = make_quant_linear(cfg_.num_experts, D, 8, 64);
    mtp_.layer.moe.switch_gate = compact_ram ? bank_gate[0] : make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts);
    mtp_.layer.moe.switch_up = compact_ram ? bank_up[0] : make_quant_linear(cfg_.moe_intermediate_size, D, 4, 64, cfg_.num_experts);
    mtp_.layer.moe.switch_down = compact_ram ? bank_down[0] : make_quant_linear(D, cfg_.moe_intermediate_size, 4, 64, cfg_.num_experts);
    mtp_.layer.moe.shared_gate = make_quant_linear(cfg_.shared_expert_intermediate_size, D, 8, 128);
    mtp_.layer.moe.shared_up = make_quant_linear(cfg_.shared_expert_intermediate_size, D, 8, 128);
    mtp_.layer.moe.shared_down = make_quant_linear(D, cfg_.shared_expert_intermediate_size, 8, 128);
    mtp_.layer.moe.shared_expert_gate = make_quant_linear(1, D, 8, 64);
    mtp_.mixer = build_hc(false);
    mtp_.loaded = true;

    ensure_scratch(max_chunk_tokens_, std::max(64, max_seq_len / cfg_.indexer_compress_ratio + 16));
}

void Qwen4Model::ensure_scratch(int T, int max_blocks) {
    if (T <= sc_.cap_T && max_blocks <= sc_.cap_blocks) return;
    int new_T = std::max(T, std::max(sc_.cap_T, 8));
    int new_B = std::max(max_blocks, std::max(sc_.cap_blocks, 64));

    if (new_T > sc_.cap_T) {
        size_t t = static_cast<size_t>(new_T);
        size_t D = static_cast<size_t>(cfg_.hidden_size);
        size_t HC = static_cast<size_t>(cfg_.hc_count);
        size_t HC_D = HC * D;
        size_t LR = static_cast<size_t>(cfg_.hc_lowrank);
        size_t conv_dim = static_cast<size_t>(cfg_.gdn_conv_dim());
        size_t key_dim = static_cast<size_t>(cfg_.gdn_key_dim());
        size_t val_dim = static_cast<size_t>(cfg_.gdn_value_dim());
        size_t Hv = static_cast<size_t>(cfg_.linear_num_value_heads);
        size_t Hq_D = static_cast<size_t>(cfg_.num_attention_heads * cfg_.head_dim);
        size_t Hkv_D = static_cast<size_t>(cfg_.num_key_value_heads * cfg_.head_dim);
        size_t idx_H = static_cast<size_t>(cfg_.indexer_n_heads);
        size_t idx_D = static_cast<size_t>(cfg_.indexer_head_dim);
        size_t top_k = static_cast<size_t>(std::max(cfg_.num_experts_per_tok, cfg_.mtp_num_experts_per_tok));
        size_t moe_I = static_cast<size_t>(cfg_.moe_intermediate_size);
        size_t sh_I = static_cast<size_t>(cfg_.shared_expert_intermediate_size);

        auto af = [&](size_t n) { return rt_.alloc(n * sizeof(float)); };

        sc_.token_ids = rt_.alloc(t * sizeof(int32_t));
        sc_.H = af(t * HC_D);
        sc_.hc_normed = af(t * HC_D);
        sc_.hc_down = af(t * LR);
        sc_.hc_up = af(t * HC_D);
        sc_.hc_inj = af(t * HC);
        sc_.mixed = af(t * D);
        sc_.branch = af(t * D);

        sc_.ple_embeds = af(t * static_cast<size_t>(cfg_.ple_embed_dim));
        sc_.ple_k_raw = af(t * HC_D);
        sc_.ple_k = af(t * HC_D);
        sc_.ple_q = af(t * HC_D);
        sc_.ple_v = af(t * D);
        sc_.ple_gated = af(t * HC_D);
        sc_.ple_normed = af(t * HC_D);
        sc_.ple_conv_out = af(t * HC_D);

        sc_.gdn_qkv = af(t * conv_dim);
        sc_.gdn_zba = af(t * (val_dim + 2u * Hv));
        sc_.gdn_z = af(t * val_dim);
        sc_.gdn_a = af(t * Hv);
        sc_.gdn_b = af(t * Hv);
        sc_.gdn_q = af(t * key_dim);
        sc_.gdn_k = af(t * key_dim);
        sc_.gdn_v = af(t * val_dim);
        sc_.gdn_g = af(t * Hv);
        sc_.gdn_beta = af(t * Hv);
        sc_.gdn_y = af(t * val_dim);
        sc_.gdn_normed = af(t * val_dim);
        size_t n_chunks16 = (t + 15u) / 16u;
        size_t t_pad16 = n_chunks16 * 16u;
        size_t Dk = static_cast<size_t>(cfg_.linear_key_head_dim);
        size_t Dv = static_cast<size_t>(cfg_.linear_value_head_dim);
        sc_.gdn_chunk_W = af(Hv * t_pad16 * Dk);
        sc_.gdn_chunk_U = af(Hv * t_pad16 * Dv);
        sc_.gdn_chunk_Qs = af(Hv * t_pad16 * Dk);
        sc_.gdn_chunk_Ke = af(Hv * t_pad16 * Dk);
        sc_.gdn_chunk_M = af(Hv * n_chunks16 * 256u);
        sc_.gdn_chunk_decay = af(Hv * n_chunks16);

        sc_.qsa_qg = af(t * 2 * Hq_D);
        sc_.qsa_q = af(t * Hq_D);
        sc_.qsa_gate = af(t * Hq_D);
        sc_.qsa_k = af(t * Hkv_D);
        sc_.qsa_v = af(t * Hkv_D);
        sc_.qsa_iqk = af(t * (idx_H + 1) * idx_D);
        sc_.qsa_iq = af(t * idx_H * idx_D);
        sc_.qsa_sel_blocks = rt_.alloc(t * static_cast<size_t>(cfg_.block_topk()) * sizeof(uint32_t));
        sc_.qsa_attn_out = af(t * Hq_D);
        size_t split_t = std::min<size_t>(t, 8u);
        sc_.qsa_split_out = af(split_t * Hq_D * 8u);
        sc_.qsa_split_ms = af(split_t * static_cast<size_t>(cfg_.num_attention_heads) * 8u * 2u);

        sc_.moe_logits = af(t * static_cast<size_t>(std::max(cfg_.num_experts, cfg_.mtp_num_experts)));
        sc_.moe_ids = rt_.alloc(t * top_k * sizeof(int32_t));
        sc_.moe_weights = af(t * top_k);
        sc_.moe_sorted_tk = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_single_tk = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_tile_expert = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_tile_offset = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_tile_count = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_mma_tile_expert = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_mma_tile_offset = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_mma_tile_count = rt_.alloc(t * top_k * sizeof(uint32_t));
        sc_.moe_indirect_args = rt_.alloc(36 * sizeof(uint32_t));
        sc_.moe_gate = af(t * top_k * moe_I);
        sc_.moe_up = af(t * top_k * moe_I);
        sc_.moe_act = af(t * top_k * moe_I);
        sc_.moe_down = af(t * top_k * D);
        sc_.shared_gate = af(t * sh_I);
        sc_.shared_up = af(t * sh_I);
        sc_.shared_act = af(t * sh_I);
        sc_.shared_out = af(t * D);
        sc_.shared_scale = af(t);
        if (num_moe_ssd_layers_ > 0 && max_ssd_experts_ > 0) {
            sc_.moe_local_ids = rt_.alloc(t * top_k * sizeof(int32_t));
        }

        sc_.mtp_embed = af(t * D);
        sc_.mtp_embed_norm = af(t * D);
        sc_.mtp_proj_embed = af(t * D);
        sc_.mtp_hid_norm = af(t * HC_D);
        sc_.mtp_proj_hid = af(t * HC_D);
        sc_.logits = af(t * static_cast<size_t>(cfg_.vocab_size));
        sc_.argmax_part_vals = af(t * 64u);
        sc_.argmax_part_idxs = rt_.alloc(t * 64u * sizeof(uint32_t));
        sc_.argmax_ids = rt_.alloc(t * sizeof(int32_t));
        sc_.cap_T = new_T;
    }

    if (new_B > sc_.cap_blocks || new_T == sc_.cap_T) {
        sc_.qsa_idx_scores = rt_.alloc(static_cast<size_t>(sc_.cap_T) * static_cast<size_t>(new_B) * sizeof(float));
        sc_.cap_blocks = new_B;
    }
}

SequenceState Qwen4Model::create_state(int max_seq_len) const {
    SequenceState st;
    st.max_seq = max_seq_len > 0 ? max_seq_len : max_seq_default_;
    st.max_verify_steps = 8;
    st.kv_dtype = kv_dtype_;
    st.gdn_bf16 = gdn_bf16_;
    size_t kv_elem = (kv_dtype_ == KvCacheDType::Q8) ? 1u : (kv_dtype_ == KvCacheDType::BF16 ? 2u : 4u);
    size_t ik_elem = (kv_dtype_ == KvCacheDType::F32) ? 4u : 2u;
    size_t gdn_elem = gdn_bf16_ ? sizeof(uint16_t) : sizeof(float);
    int max_blocks = st.max_seq / cfg_.indexer_compress_ratio + 2;

    size_t gdn_conv_floats = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdn_conv_dim();
    size_t gdn_ssm_floats = static_cast<size_t>(cfg_.linear_num_value_heads) *
                            cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    size_t ple_conv_floats = static_cast<size_t>((cfg_.ple_conv_kernel_size - 1) * cfg_.ngram_size) *
                             static_cast<size_t>(cfg_.hc_count * cfg_.hidden_size);

    auto init_qsa_state = [&](QsaLayerState& qs) {
        qs.seq_len = 0;
        qs.max_seq = st.max_seq;
        qs.pooled_blocks = 0;
        size_t kv_bytes = static_cast<size_t>(cfg_.num_key_value_heads) * st.max_seq * cfg_.head_dim * kv_elem;
        qs.k_cache = rt_.alloc(kv_bytes);
        qs.v_cache = rt_.alloc(kv_bytes);
        size_t scale_bytes = (kv_dtype_ == KvCacheDType::Q8)
                                 ? (static_cast<size_t>(cfg_.num_key_value_heads) * st.max_seq * sizeof(float))
                                 : sizeof(float);
        qs.k_scales = rt_.alloc(scale_bytes);
        qs.v_scales = rt_.alloc(scale_bytes);
        qs.ik_raw_cache = rt_.alloc(static_cast<size_t>(st.max_seq) * cfg_.indexer_head_dim * ik_elem);
        qs.ipos_cache = rt_.alloc(static_cast<size_t>(st.max_seq) * sizeof(int32_t));
        qs.ik_pooled_cache = rt_.alloc(static_cast<size_t>(max_blocks) * cfg_.indexer_head_dim * ik_elem);
    };

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (layers_[i].is_linear) {
            GdnLayerState gs;
            gs.conv_state = rt_.alloc(gdn_conv_floats * sizeof(float));
            gs.conv_state_alt = rt_.alloc(gdn_conv_floats * sizeof(float));
            gs.ssm_state = rt_.alloc(gdn_ssm_floats * gdn_elem);
            if (mtp_.loaded) {
                size_t mv = static_cast<size_t>(st.max_verify_steps);
                gs.verify_qkv_buf = rt_.alloc(mv * cfg_.gdn_conv_dim() * sizeof(float));
                gs.pre_ssm_state = rt_.alloc(gdn_ssm_floats * gdn_elem);
                gs.verify_q = rt_.alloc(mv * cfg_.gdn_key_dim() * sizeof(float));
                gs.verify_k = rt_.alloc(mv * cfg_.gdn_key_dim() * sizeof(float));
                gs.verify_v = rt_.alloc(mv * cfg_.gdn_value_dim() * sizeof(float));
                gs.verify_g = rt_.alloc(mv * cfg_.linear_num_value_heads * sizeof(float));
                gs.verify_beta = rt_.alloc(mv * cfg_.linear_num_value_heads * sizeof(float));
            }
            st.gdn.push_back(std::move(gs));
        } else {
            QsaLayerState qs;
            init_qsa_state(qs);
            st.qsa.push_back(std::move(qs));
        }
        if (layers_[i].has_ple) {
            PleLayerState ps;
            ps.layer_idx = i;
            ps.history.assign(static_cast<size_t>(cfg_.ngram_size - 1), cfg_.primary_eos_token_id);
            ps.conv_state = rt_.alloc(ple_conv_floats * sizeof(float));
            ps.conv_state_alt = rt_.alloc(ple_conv_floats * sizeof(float));
            if (mtp_.loaded) {
                ps.verify_norm_buf = rt_.alloc(static_cast<size_t>(st.max_verify_steps) *
                                               cfg_.hc_count * cfg_.hidden_size * sizeof(float));
            }
            st.ple.push_back(std::move(ps));
        }
    }

    if (mtp_.loaded) {
        init_qsa_state(st.mtp_qsa);
    }

    reset_state(st);
    return st;
}

void Qwen4Model::reset_state(SequenceState& st, bool zero_gdn) const {
    st.num_tokens = 0;
    st.mtp_hist_offset = 0;
    for (auto& g : st.gdn) {
        if (zero_gdn) {
            std::memset(g.conv_state.contents(), 0, g.conv_state.nbytes());
            std::memset(g.ssm_state.contents(), 0, g.ssm_state.nbytes());
        }
        g.saved_conv_prefix.clear();
    }
    for (auto& p : st.ple) {
        p.history.assign(static_cast<size_t>(cfg_.ngram_size - 1), cfg_.primary_eos_token_id);
        if (zero_gdn) {
            std::memset(p.conv_state.contents(), 0, p.conv_state.nbytes());
        }
    }
    for (auto& q : st.qsa) {
        q.seq_len = 0;
        q.pooled_blocks = 0;
        q.saved_seq_len = 0;
    }
    st.mtp_qsa.seq_len = 0;
    st.mtp_qsa.pooled_blocks = 0;
    st.mtp_qsa.saved_seq_len = 0;
}

// ============================================================================
// GPU Dispatch Encoders
// ============================================================================

static uint32_t log2_pow2(uint32_t x) {
    uint32_t s = 0;
    while (x > 1u) { x >>= 1; ++s; }
    return s;
}

void Qwen4Model::encode_linear(const LinearWeight& w, GpuSlice x, GpuSlice y, uint32_t T) {
    LinearParams p{};
    p.T = T;
    p.K = w.in_features;
    p.N = w.out_features;
    p.bits = w.bits;
    p.group_size = w.group_size;
    p.weight_dt = w.weight_dt;
    p.scale_dt = w.scale_dt;
    p.packed_cols = w.packed_cols;
    p.row_offset = w.row_offset;
    p.gs_shift = (w.group_size > 0) ? log2_pow2(w.group_size) : 6u;

    bool pow2_gs = (w.group_size >= 32u) && ((w.group_size & (w.group_size - 1u)) == 0u);

    if (w.bits == 0u) {
        Dim3 grid{div_up(p.N, 4u), div_up(T, 4u), 1u};
        GpuSlice bufs[3] = {x, w.weight, y};
        rt_.dispatch("dense_mm_small_t", grid, Dim3{32u, 4u, 1u}, bufs, 3, &p, sizeof(p), 3);
    } else if (w.bits == 4u && pow2_gs && (w.in_features % 32u == 0u)) {
        GpuSlice bufs[5] = {x, w.weight, w.scales, w.biases, y};
        if (T == 1u) {
            rt_.dispatch("qmm_4bit_t1", Dim3{div_up(p.N, 16u), 1u, 1u}, Dim3{32u, 4u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        } else if (T >= 9u && p.N >= 32u) {
            rt_.dispatch("qmm_4bit_mma32", Dim3{div_up(p.N, 64u), div_up(T, 32u), 1u}, Dim3{256u, 1u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        } else {
            rt_.dispatch("qmm_4bit_small_t", Dim3{div_up(p.N, 16u), div_up(T, 4u), 1u}, Dim3{32u, 8u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        }
    } else if (w.bits == 8u && pow2_gs && (w.in_features % 32u == 0u)) {
        GpuSlice bufs[5] = {x, w.weight, w.scales, w.biases, y};
        if (T == 1u) {
            if (p.N >= 512u && (p.N & 3u) == 0u) {
                rt_.dispatch("qmm_8bit_t1_fast4", Dim3{div_up(p.N, 16u), 1u, 1u}, Dim3{32u, 4u, 1u},
                             bufs, 5, &p, sizeof(p), 5);
            } else {
                rt_.dispatch("qmm_8bit_t1", Dim3{div_up(p.N, 8u), 1u, 1u}, Dim3{32u, 4u, 1u},
                             bufs, 5, &p, sizeof(p), 5);
            }
        } else if (T >= 9u && p.N >= 32u) {
            rt_.dispatch("qmm_8bit_mma32", Dim3{div_up(p.N, 64u), div_up(T, 32u), 1u}, Dim3{256u, 1u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        } else {
            rt_.dispatch("qmm_8bit_small_t", Dim3{div_up(p.N, 16u), div_up(T, 4u), 1u}, Dim3{32u, 8u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        }
    } else if ((w.bits == 2u || w.bits == 3u) && pow2_gs && (w.in_features % 32u == 0u)) {
        GpuSlice bufs[5] = {x, w.weight, w.scales, w.biases, y};
        if (T == 1u) {
            const char* kn = (w.bits == 2u) ? "qmm_2bit_t1" : "qmm_3bit_t1";
            rt_.dispatch(kn, Dim3{div_up(p.N, 16u), 1u, 1u}, Dim3{32u, 4u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        } else if (T >= 9u && p.N >= 32u) {
            const char* kn = (w.bits == 2u) ? "qmm_2bit_mma32" : "qmm_3bit_mma32";
            rt_.dispatch(kn, Dim3{div_up(p.N, 64u), div_up(T, 32u), 1u}, Dim3{256u, 1u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        } else {
            const char* kn = (w.bits == 2u) ? "qmm_2bit_small_t" : "qmm_3bit_small_t";
            rt_.dispatch(kn, Dim3{div_up(p.N, 16u), div_up(T, 4u), 1u}, Dim3{32u, 8u, 1u},
                         bufs, 5, &p, sizeof(p), 5);
        }
    } else {
        GpuSlice bufs[5] = {x, w.weight, w.scales, w.biases, y};
        rt_.dispatch("qmm_generic_small_t", Dim3{div_up(p.N, 4u), div_up(T, 4u), 1u}, Dim3{32u, 4u, 1u},
                     bufs, 5, &p, sizeof(p), 5);
    }
}

void Qwen4Model::encode_rmsnorm(GpuSlice x, GpuSlice gamma, GpuSlice y,
                                uint32_t rows, uint32_t dim, uint32_t weight_mod) {
    RmsNormParams p{rows, dim, weight_mod, cfg_.rms_norm_eps};
    GpuSlice bufs[3] = {x, gamma, y};
    rt_.dispatch("rmsnorm_f32", Dim3{rows, 1, 1}, Dim3{256, 1, 1}, bufs, 3, &p, sizeof(p), 3);
}

void Qwen4Model::encode_hc_mix(const HyperConnWeights& hc, GpuSlice H,
                               GpuSlice mixed_out, GpuSlice inj_out, uint32_t T, bool skip_norm) {
    uint32_t HC = static_cast<uint32_t>(cfg_.hc_count);
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t LR = static_cast<uint32_t>(cfg_.hc_lowrank);
    float inv_hc = 1.0f / static_cast<float>(HC);
    auto is_pow2_gs = [](uint32_t gs) { return gs >= 32u && ((gs & (gs - 1u)) == 0u); };

    if (!skip_norm) {
        encode_rmsnorm(H, hc.hc_norm_gamma.slice(), sc_.hc_normed.slice(), T * HC, D, HC * D);
        rt_.barrier();
    }

    // Stage 1: single fused dispatch for hc.down + hc.inject on T=1 8-bit, or concurrent dispatches.
    bool fused_down = (T == 1u && hc.down.bits == 8u && hc.down.row_offset == 0u &&
                       is_pow2_gs(hc.down.group_size) && (hc.down.in_features % 32u == 0u));
    bool fused_inj = (fused_down && hc.has_inject && hc.inject.bits == 8u && hc.inject.row_offset == 0u &&
                      hc.inject.group_size == hc.down.group_size && hc.inject.scale_dt == hc.down.scale_dt &&
                      hc.inject.in_features == hc.down.in_features);
    if (fused_inj) {
        struct HcDownFusedParams { uint32_t K, N, hc_count, scale_dt, gs_shift; float inv_hc; };
        HcDownFusedParams dp{hc.down.in_features, hc.down.out_features, HC, hc.down.scale_dt,
                             log2_pow2(hc.down.group_size), inv_hc};
        GpuSlice b[9] = {sc_.hc_normed.slice(),
                         hc.down.weight, hc.down.scales, hc.down.biases, sc_.hc_down.slice(),
                         hc.inject.weight, hc.inject.scales, hc.inject.biases, inj_out};
        rt_.dispatch("hc_down_inj_8bit_t1", Dim3{div_up(dp.N + HC, 4u), 1u, 1u}, Dim3{32u, 4u, 1u},
                     b, 9, &dp, sizeof(dp), 9);
    } else if (fused_down) {
        struct HcDownFusedParams { uint32_t K, N, hc_count, scale_dt, gs_shift; float inv_hc; };
        HcDownFusedParams dp{hc.down.in_features, hc.down.out_features, 0u, hc.down.scale_dt,
                             log2_pow2(hc.down.group_size), inv_hc};
        GpuSlice b[5] = {sc_.hc_normed.slice(), hc.down.weight, hc.down.scales, hc.down.biases,
                         sc_.hc_down.slice()};
        rt_.dispatch("hc_down_silu_8bit_t1", Dim3{div_up(dp.N, 4u), 1u, 1u}, Dim3{32u, 4u, 1u},
                     b, 5, &dp, sizeof(dp), 5);
        if (hc.has_inject) {
            encode_linear(hc.inject, sc_.hc_normed.slice(), inj_out, T);
        }
    } else {
        encode_linear(hc.down, sc_.hc_normed.slice(), sc_.hc_down.slice(), T);
        if (hc.has_inject) {
            encode_linear(hc.inject, sc_.hc_normed.slice(), inj_out, T);
        }
    }
    rt_.barrier();

    if (!fused_down) {
        struct HcScaleParams { uint32_t count; float inv_hc; };
        HcScaleParams sp_down{T * LR, inv_hc};
        GpuSlice b[1] = {sc_.hc_down.slice()};
        rt_.dispatch_threads("hc_silu_div", Dim3{T * LR, 1, 1}, Dim3{std::min(256u, T * LR), 1, 1},
                             b, 1, &sp_down, sizeof(sp_down), 1);
        rt_.barrier();
    }

    // Stage 2: fused hc.up + stream mix for 8-bit K<=256 (T=1..8), else unfused fallback.
    bool fused_up = (T <= 8u && hc.up.bits == 8u && hc.up.row_offset == 0u &&
                     is_pow2_gs(hc.up.group_size) && (LR % 32u == 0u) && LR <= 256u);
    if (fused_up) {
        struct HcUpMixParams { uint32_t T, hc_count, D, K, scale_dt, gs_shift; float inv_hc; };
        HcUpMixParams up{T, HC, D, LR, hc.up.scale_dt, log2_pow2(hc.up.group_size), inv_hc};
        GpuSlice b[6] = {sc_.hc_down.slice(), sc_.hc_normed.slice(),
                         hc.up.weight, hc.up.scales, hc.up.biases, mixed_out};
        if (T == 1u) {
            rt_.dispatch("hc_up_mix_8bit_t1", Dim3{div_up(D, 4u), 1u, 1u}, Dim3{32u, 4u, 1u},
                         b, 6, &up, sizeof(up), 6);
        } else {
            rt_.dispatch("hc_up_mix_8bit_small_t", Dim3{div_up(D, 8u), div_up(T, 4u), 1u},
                         Dim3{32u, 8u, 1u}, b, 6, &up, sizeof(up), 6);
        }
    } else {
        encode_linear(hc.up, sc_.hc_down.slice(), sc_.hc_up.slice(), T);
        rt_.barrier();
        HcParams hp{T, HC, D, LR};
        GpuSlice b[3] = {sc_.hc_up.slice(), sc_.hc_normed.slice(), mixed_out};
        rt_.dispatch_threads("hc_mix_streams", Dim3{D, T, 1}, Dim3{std::min(256u, D), 1, 1},
                             b, 3, &hp, sizeof(hp), 3);
    }
    rt_.barrier();
}

void Qwen4Model::encode_hc_write(GpuSlice H, GpuSlice branch, GpuSlice inj, uint32_t T) {
    uint32_t HC = static_cast<uint32_t>(cfg_.hc_count);
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    HcParams hp{T, HC, D, static_cast<uint32_t>(cfg_.hc_lowrank)};
    GpuSlice b[3] = {H, branch, inj};
    rt_.dispatch_threads("hc_write_residual", Dim3{D, T, 1}, Dim3{std::min(256u, D), 1, 1},
                         b, 3, &hp, sizeof(hp), 3);
    rt_.barrier();
}

void Qwen4Model::encode_hc_write_and_norm(GpuSlice H, GpuSlice branch, GpuSlice inj,
                                          GpuSlice next_gamma, uint32_t T) {
    uint32_t HC = static_cast<uint32_t>(cfg_.hc_count);
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    struct HcWriteNormParams { uint32_t rows, hc_count, D; float eps; };
    HcWriteNormParams p{T * HC, HC, D, cfg_.rms_norm_eps};
    GpuSlice b[5] = {H, branch, inj, next_gamma, sc_.hc_normed.slice()};
    rt_.dispatch("hc_write_and_rmsnorm_f32", Dim3{T * HC, 1u, 1u}, Dim3{256u, 1u, 1u},
                 b, 5, &p, sizeof(p), 5);
    rt_.barrier();
}

void Qwen4Model::encode_argmax_rows(GpuSlice logits, GpuSlice out_ids, uint32_t V, uint32_t T_rows) {
    if (V >= 4096u) {
        uint32_t adims[2] = {V, T_rows};
        GpuSlice b1[3] = {logits, sc_.argmax_part_vals.slice(), sc_.argmax_part_idxs.slice()};
        rt_.dispatch("argmax_rows_split64", Dim3{64u, T_rows, 1u}, Dim3{256u, 1u, 1u},
                     b1, 3, adims, sizeof(adims), 3);
        rt_.barrier();
        GpuSlice b2[3] = {sc_.argmax_part_vals.slice(), sc_.argmax_part_idxs.slice(), out_ids};
        rt_.dispatch("argmax_rows_reduce64", Dim3{T_rows, 1u, 1u}, Dim3{64u, 1u, 1u},
                     b2, 3, &T_rows, sizeof(T_rows), 3);
    } else {
        uint32_t adims[2] = {V, T_rows};
        GpuSlice b[2] = {logits, out_ids};
        rt_.dispatch("argmax_rows", Dim3{T_rows, 1u, 1u}, Dim3{256u, 1u, 1u}, b, 2, adims, sizeof(adims), 2);
    }
}

void Qwen4Model::encode_ple_gpu(const PleWeights& w, PleLayerState& st, GpuSlice H, uint32_t T) {
    uint32_t HC = static_cast<uint32_t>(cfg_.hc_count);
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t HC_D = HC * D;

    // Concurrent: key_proj || value_proj || query RMSNorm
    encode_linear(w.key_proj, sc_.ple_embeds.slice(), sc_.ple_k_raw.slice(), T);
    encode_linear(w.value_proj, sc_.ple_embeds.slice(), sc_.ple_v.slice(), T);
    encode_rmsnorm(H, w.norm_query_gamma.slice(), sc_.ple_q.slice(), T * HC, D, HC_D);
    rt_.barrier();

    encode_rmsnorm(sc_.ple_k_raw.slice(), w.norm_key_gamma.slice(), sc_.ple_k.slice(), T * HC, D, HC_D);
    rt_.barrier();

    PleGateParams pgp{T, HC, D};
    {
        GpuSlice b[4] = {sc_.ple_k.slice(), sc_.ple_q.slice(), sc_.ple_v.slice(), sc_.ple_gated.slice()};
        rt_.dispatch("ple_gate_values", Dim3{HC, T, 1}, Dim3{256, 1, 1}, b, 4, &pgp, sizeof(pgp), 4);
    }
    rt_.barrier();

    encode_rmsnorm(sc_.ple_gated.slice(), w.norm_conv_gamma.slice(), sc_.ple_normed.slice(), T * HC, D, HC_D);
    rt_.barrier();

    uint32_t dil = static_cast<uint32_t>(cfg_.ngram_size);
    uint32_t K = static_cast<uint32_t>(cfg_.ple_conv_kernel_size);
    uint32_t state_len = (K - 1u) * dil;
    Conv1dParams cp{T, HC_D, K, dil, state_len, 1u};
    {
        GpuSlice b[5] = {st.conv_state.slice(), sc_.ple_normed.slice(), w.conv1d_w.slice(),
                         sc_.ple_conv_out.slice(), st.conv_state_alt.slice()};
        rt_.dispatch_threads("depthwise_conv1d_stateful", Dim3{HC_D, T, 1},
                             Dim3{std::min(256u, HC_D), 1, 1}, b, 5, &cp, sizeof(cp), 5);
    }
    std::swap(st.conv_state, st.conv_state_alt);
    rt_.barrier();

    uint32_t count = T * HC_D;
    {
        GpuSlice b[3] = {H, sc_.ple_gated.slice(), sc_.ple_conv_out.slice()};
        rt_.dispatch_threads("add_two_inplace", Dim3{count, 1, 1}, Dim3{std::min(256u, count), 1, 1},
                             b, 3, &count, sizeof(count), 3);
    }
    rt_.barrier();
}

void Qwen4Model::encode_gdn(const GdnWeights& w, GdnLayerState& st, GpuSlice x, GpuSlice out,
                            uint32_t T, bool capture_verify) {
    uint32_t K = static_cast<uint32_t>(cfg_.linear_conv_kernel_dim);
    uint32_t state_len = K - 1u;
    uint32_t Hk = static_cast<uint32_t>(cfg_.linear_num_key_heads);
    uint32_t Hv = static_cast<uint32_t>(cfg_.linear_num_value_heads);
    uint32_t Dk = static_cast<uint32_t>(cfg_.linear_key_head_dim);
    uint32_t Dv = static_cast<uint32_t>(cfg_.linear_value_head_dim);
    uint32_t val_dim = Hv * Dv;
    uint32_t zba_stride = val_dim + 2u * Hv;

    // Stage 1 (concurrent): in_proj_qkv || fused in_proj_zba (2 dispatches instead of 4!)
    encode_linear(w.in_proj_qkv, x, sc_.gdn_qkv.slice(), T);
    if (w.has_fused_zba) {
        encode_linear(w.in_proj_zba, x, sc_.gdn_zba.slice(), T);
    } else {
        encode_linear(w.in_proj_z, x, sc_.gdn_z.slice(), T);
        encode_linear(w.in_proj_b, x, sc_.gdn_b.slice(), T);
        encode_linear(w.in_proj_a, x, sc_.gdn_a.slice(), T);
    }
    rt_.barrier();

    bool save_replay = capture_verify && T > 1u && st.pre_ssm_state.valid();
    GpuSlice q_buf = save_replay ? st.verify_q.slice() : sc_.gdn_q.slice();
    GpuSlice k_buf = save_replay ? st.verify_k.slice() : sc_.gdn_k.slice();
    GpuSlice v_buf = save_replay ? st.verify_v.slice() : sc_.gdn_v.slice();
    GpuSlice g_buf = save_replay ? st.verify_g.slice() : sc_.gdn_g.slice();
    GpuSlice b_buf = save_replay ? st.verify_beta.slice() : sc_.gdn_beta.slice();

    // Stage 2 (concurrent, 1 barrier instead of 2!): fused depthwise conv1d + SiLU + split + L2Norm || gate computation
    struct GdnFusedConvSplitParams { uint32_t T, Hk, Hv, Dk, Dv, K_conv, state_len; };
    GdnFusedConvSplitParams fcp{T, Hk, Hv, Dk, Dv, K, state_len};
    {
        GpuSlice b[7] = {st.conv_state.slice(), sc_.gdn_qkv.slice(), w.conv1d_w.slice(),
                         st.conv_state_alt.slice(), q_buf, k_buf, v_buf};
        rt_.dispatch("gdn_conv1d_silu_split_l2norm", Dim3{2u * Hk + Hv, T, 1u}, Dim3{32u, 1u, 1u},
                     b, 7, &fcp, sizeof(fcp), 7);
    }
    std::swap(st.conv_state, st.conv_state_alt);

    if (w.has_fused_zba) {
        struct GdnGatesZbaParams { uint32_t Hv, T, val_dim, zba_stride; };
        GdnGatesZbaParams gp{Hv, T, val_dim, zba_stride};
        GpuSlice b[5] = {sc_.gdn_zba.slice(), w.A_log.slice(), w.dt_bias.slice(), g_buf, b_buf};
        rt_.dispatch_threads("gdn_compute_gates_zba", Dim3{Hv, T, 1u}, Dim3{std::min(32u, Hv), 1u, 1u},
                             b, 5, &gp, sizeof(gp), 5);
    } else {
        uint32_t gate_dims[2] = {Hv, T};
        GpuSlice b[6] = {sc_.gdn_a.slice(), sc_.gdn_b.slice(), w.A_log.slice(), w.dt_bias.slice(),
                         g_buf, b_buf};
        rt_.dispatch_threads("gdn_compute_gates", Dim3{Hv, T, 1u}, Dim3{std::min(32u, Hv), 1u, 1u},
                             b, 6, gate_dims, sizeof(gate_dims), 6);
    }
    rt_.barrier();

    uint32_t s_bf16 = gdn_bf16_ ? 1u : 0u;
    if (!save_replay && T >= 16u && Dk == 128u && (Dv % 16u == 0u)) {
        // Exact Chunked Parallel GDN (WY transform + FP32 hardware simdgroup_float8x8 MMA)!
        uint32_t num_chunks = div_up(T, 16u);
        GdnChunkParams cp16{T, num_chunks, Hk, Hv, Dv, s_bf16};
        {
            GpuSlice b[11] = {q_buf, k_buf, v_buf, g_buf, b_buf,
                              sc_.gdn_chunk_W.slice(), sc_.gdn_chunk_U.slice(),
                              sc_.gdn_chunk_Qs.slice(), sc_.gdn_chunk_Ke.slice(),
                              sc_.gdn_chunk_M.slice(), sc_.gdn_chunk_decay.slice()};
            rt_.dispatch("gdn_chunk16_prep", Dim3{Hv, num_chunks, 1u}, Dim3{128u, 1u, 1u},
                         b, 11, &cp16, sizeof(cp16), 11);
        }
        rt_.barrier();
        {
            GpuSlice b[8] = {sc_.gdn_chunk_W.slice(), sc_.gdn_chunk_U.slice(),
                             sc_.gdn_chunk_Qs.slice(), sc_.gdn_chunk_Ke.slice(),
                             sc_.gdn_chunk_M.slice(), sc_.gdn_chunk_decay.slice(),
                             st.ssm_state.slice(), sc_.gdn_y.slice()};
            rt_.dispatch("gdn_chunk16_state_mma", Dim3{Dv / 16u, Hv, 1u}, Dim3{128u, 1u, 1u},
                         b, 8, &cp16, sizeof(cp16), 8);
        }
        rt_.barrier();
    } else {
        GdnRecurParams rp{T, Hk, Hv, Dk, Dv, save_replay ? 1u : 0u, s_bf16};
        {
            GpuSlice pre = st.pre_ssm_state.valid() ? st.pre_ssm_state.slice() : st.ssm_state.slice();
            GpuSlice b[8] = {q_buf, k_buf, v_buf, g_buf, b_buf, st.ssm_state.slice(), sc_.gdn_y.slice(), pre};
            uint32_t tg_y = std::min(4u, Dv);
            rt_.dispatch_threads("gdn_recurrence", Dim3{32u, Dv, Hv}, Dim3{32u, tg_y, 1u},
                                 b, 8, &rp, sizeof(rp), 8);
        }
        rt_.barrier();
    }

    struct GdnNormGateStridedParams {
        uint32_t T, Hv, Dv;
        float eps;
        uint32_t use_sigmoid;
        uint32_t z_stride;
    };
    GdnNormGateStridedParams ngp{T, Hv, Dv, cfg_.rms_norm_eps,
                                 cfg_.output_gate_type == "sigmoid" ? 1u : 0u,
                                 w.has_fused_zba ? zba_stride : val_dim};
    {
        GpuSlice z_slice = w.has_fused_zba ? sc_.gdn_zba.slice() : sc_.gdn_z.slice();
        GpuSlice b[4] = {sc_.gdn_y.slice(), z_slice, w.norm_w.slice(), sc_.gdn_normed.slice()};
        rt_.dispatch("gdn_rmsnorm_gated", Dim3{Hv, T, 1}, Dim3{32, 1, 1}, b, 4, &ngp, sizeof(ngp), 4);
    }
    rt_.barrier();

    encode_linear(w.out_proj, sc_.gdn_normed.slice(), out, T);
    rt_.barrier();
}

void Qwen4Model::encode_qsa(const QsaWeights& w, QsaLayerState& st, GpuSlice x, GpuSlice out,
                            uint32_t T, float rope_theta) {
    uint32_t past_len = static_cast<uint32_t>(st.seq_len);
    uint32_t new_len = past_len + T;
    if (static_cast<int>(new_len) > st.max_seq) {
        throw std::runtime_error("Sequence length exceeded KV cache max_seq (" +
                                 std::to_string(st.max_seq) + ")");
    }
    uint32_t Hq = static_cast<uint32_t>(cfg_.num_attention_heads);
    uint32_t Hkv = static_cast<uint32_t>(cfg_.num_key_value_heads);
    uint32_t D = static_cast<uint32_t>(cfg_.head_dim);
    uint32_t rot_dim = static_cast<uint32_t>(cfg_.rotary_dim());
    uint32_t idx_H = static_cast<uint32_t>(cfg_.indexer_n_heads);
    uint32_t idx_D = static_cast<uint32_t>(cfg_.indexer_head_dim);
    uint32_t comp = static_cast<uint32_t>(cfg_.indexer_compress_ratio);
    uint32_t topk = static_cast<uint32_t>(cfg_.block_topk());
    uint32_t kv_dt = static_cast<uint32_t>(kv_dtype_);
    uint32_t ik_bf16 = (kv_dtype_ != KvCacheDType::F32) ? 1u : 0u;

    // Stage 1 (concurrent): all 4 QSA input projections share x in L1/L2 cache!
    encode_linear(w.q_proj, x, sc_.qsa_qg.slice(), T);
    encode_linear(w.k_proj, x, sc_.qsa_k.slice(), T);
    encode_linear(w.v_proj, x, sc_.qsa_v.slice(), T);
    encode_linear(w.idx_qk_proj, x, sc_.qsa_iqk.slice(), T);
    rt_.barrier();

    // Stage 2 (concurrent): main QKV norm+RoPE+append || indexer Q/K prep
    QsaPrepParams qp{T, past_len, static_cast<uint32_t>(st.max_seq), Hq, Hkv, D, rot_dim,
                     rope_theta, cfg_.rms_norm_eps, kv_dt};
    {
        GpuSlice b[11] = {sc_.qsa_qg.slice(), sc_.qsa_k.slice(), sc_.qsa_v.slice(),
                          w.q_norm_gamma.slice(), w.k_norm_gamma.slice(),
                          sc_.qsa_q.slice(), sc_.qsa_gate.slice(),
                          st.k_cache.slice(), st.v_cache.slice(),
                          st.k_scales.slice(), st.v_scales.slice()};
        rt_.dispatch("qsa_prep_qkv_append", Dim3{Hq + Hkv, T, 1}, Dim3{32, 1, 1},
                     b, 11, &qp, sizeof(qp), 11);
    }
    IndexerPrepParams ip{T, past_len, idx_H, idx_D, rot_dim, rope_theta, cfg_.rms_norm_eps, ik_bf16};
    {
        GpuSlice b[5] = {sc_.qsa_iqk.slice(), w.idx_q_norm_gamma.slice(), sc_.qsa_iq.slice(),
                         st.ik_raw_cache.slice(), st.ipos_cache.slice()};
        rt_.dispatch("qsa_indexer_prep", Dim3{idx_H + 1u, T, 1}, Dim3{32, 1, 1},
                     b, 5, &ip, sizeof(ip), 5);
    }
    rt_.barrier();

    uint32_t max_complete_blocks = new_len / comp;
    if (static_cast<int>(max_complete_blocks) > st.pooled_blocks) {
        uint32_t start_b = static_cast<uint32_t>(st.pooled_blocks);
        uint32_t num_b = max_complete_blocks - start_b;
        IndexerPoolParams pp{start_b, num_b, comp, idx_D, rot_dim, rope_theta, cfg_.rms_norm_eps, ik_bf16};
        GpuSlice b[4] = {st.ik_raw_cache.slice(), st.ipos_cache.slice(),
                         w.idx_k_norm_gamma.slice(), st.ik_pooled_cache.slice()};
        rt_.dispatch("qsa_indexer_pool_blocks", Dim3{num_b, 1, 1}, Dim3{32, 1, 1},
                     b, 4, &pp, sizeof(pp), 4);
        st.pooled_blocks = static_cast<int>(max_complete_blocks);
        rt_.barrier();
    }

    if (max_complete_blocks > topk) {
        IndexerScoreParams sp{T, past_len, idx_H, idx_D, max_complete_blocks, comp, topk, ik_bf16};
        {
            GpuSlice b[3] = {sc_.qsa_iq.slice(), st.ik_pooled_cache.slice(), sc_.qsa_idx_scores.slice()};
            rt_.dispatch("qsa_indexer_scores", Dim3{div_up(max_complete_blocks, 4u), T, 1},
                         Dim3{32, 4, 1}, b, 3, &sp, sizeof(sp), 3);
        }
        rt_.barrier();
        {
            GpuSlice b[2] = {sc_.qsa_idx_scores.slice(), sc_.qsa_sel_blocks.slice()};
            rt_.dispatch("qsa_select_topk_blocks", Dim3{T, 1, 1}, Dim3{256, 1, 1},
                         b, 2, &sp, sizeof(sp), 2);
        }
        rt_.barrier();
    }

    uint32_t max_attend = (max_complete_blocks > topk) ? (topk * comp + comp) : new_len;
    bool use_split_kv = (T <= 4u && max_attend >= 256u);
    uint32_t num_splits = use_split_kv ? 8u : 1u;
    QsaAttnParams ap{T, past_len, static_cast<uint32_t>(st.max_seq), Hq, Hkv, D, comp, topk,
                     1.0f / std::sqrt(static_cast<float>(D)), kv_dt, num_splits};
    if (use_split_kv) {
        {
            GpuSlice b[8] = {sc_.qsa_q.slice(), st.k_cache.slice(), st.v_cache.slice(),
                             sc_.qsa_sel_blocks.slice(), sc_.qsa_split_out.slice(), sc_.qsa_split_ms.slice(),
                             st.k_scales.slice(), st.v_scales.slice()};
            rt_.dispatch("qsa_sparse_gqa_split_kv", Dim3{Hq, T, num_splits}, Dim3{128, 1, 1},
                         b, 8, &ap, sizeof(ap), 8);
        }
        rt_.barrier();
        {
            GpuSlice b[4] = {sc_.qsa_split_out.slice(), sc_.qsa_split_ms.slice(),
                             sc_.qsa_gate.slice(), sc_.qsa_attn_out.slice()};
            rt_.dispatch("qsa_sparse_gqa_reduce", Dim3{Hq, T, 1}, Dim3{std::min(256u, D), 1, 1},
                         b, 4, &ap, sizeof(ap), 4);
        }
    } else {
        GpuSlice b[8] = {sc_.qsa_q.slice(), st.k_cache.slice(), st.v_cache.slice(),
                         sc_.qsa_sel_blocks.slice(), sc_.qsa_gate.slice(), sc_.qsa_attn_out.slice(),
                         st.k_scales.slice(), st.v_scales.slice()};
        rt_.dispatch("qsa_sparse_gqa_gated", Dim3{Hq, T, 1}, Dim3{256, 1, 1},
                     b, 8, &ap, sizeof(ap), 8);
    }
    rt_.barrier();

    encode_linear(w.o_proj, sc_.qsa_attn_out.slice(), out, T);
    rt_.barrier();
    st.seq_len = static_cast<int>(new_len);
}

void Qwen4Model::encode_moe_router_only(const MoeWeights& w, GpuSlice x, uint32_t T, int top_k) {
    uint32_t E = w.router_gate.out_features;
    uint32_t K_top = static_cast<uint32_t>(top_k);
    encode_linear(w.router_gate, x, sc_.moe_logits.slice(), T);
    rt_.barrier();
    MoeRouterParams rp{T, E, K_top, cfg_.norm_topk_prob ? 1u : 0u};
    GpuSlice b[3] = {sc_.moe_logits.slice(), sc_.moe_ids.slice(), sc_.moe_weights.slice()};
    rt_.dispatch("moe_router_topk", Dim3{T, 1, 1}, Dim3{256, 1, 1}, b, 3, &rp, sizeof(rp), 3);
    rt_.barrier();
}

void Qwen4Model::encode_moe_shared_only(const MoeWeights& w, GpuSlice x, uint32_t T) {
    uint32_t I_sh = static_cast<uint32_t>(cfg_.shared_expert_intermediate_size);
    auto is_pow2_gs = [](uint32_t gs) { return gs >= 32u && ((gs & (gs - 1u)) == 0u); };
    bool can_fuse_shared_gu = (T <= 8u) &&
                              (w.shared_gate.bits == 4u || w.shared_gate.bits == 8u) &&
                              w.shared_gate.bits == w.shared_up.bits &&
                              w.shared_gate.group_size == w.shared_up.group_size &&
                              w.shared_gate.scale_dt == w.shared_up.scale_dt &&
                              w.shared_gate.row_offset == 0u && w.shared_up.row_offset == 0u &&
                              is_pow2_gs(w.shared_gate.group_size) &&
                              (w.shared_gate.in_features % 32u == 0u);

    encode_linear(w.shared_expert_gate, x, sc_.shared_scale.slice(), T);
    if (can_fuse_shared_gu) {
        LinearParams sp{};
        sp.T = T;
        sp.K = w.shared_gate.in_features;
        sp.N = w.shared_gate.out_features;
        sp.bits = w.shared_gate.bits;
        sp.group_size = w.shared_gate.group_size;
        sp.weight_dt = w.shared_gate.weight_dt;
        sp.scale_dt = w.shared_gate.scale_dt;
        sp.packed_cols = w.shared_gate.packed_cols;
        sp.row_offset = 0u;
        sp.gs_shift = log2_pow2(w.shared_gate.group_size);
        GpuSlice sb[8] = {x,
                          w.shared_gate.weight, w.shared_gate.scales, w.shared_gate.biases,
                          w.shared_up.weight, w.shared_up.scales, w.shared_up.biases,
                          sc_.shared_act.slice()};
        if (T == 1u) {
            const char* kname = (sp.bits == 4u) ? "qmm_gate_up_swiglu_4bit_t1" : "qmm_gate_up_swiglu_8bit_t1";
            rt_.dispatch(kname, Dim3{div_up(sp.N, 8u), 1u, 1u}, Dim3{32u, 4u, 1u},
                         sb, 8, &sp, sizeof(sp), 8);
        } else {
            const char* kname = (sp.bits == 4u) ? "qmm_gate_up_swiglu_4bit_small_t" : "qmm_gate_up_swiglu_8bit_small_t";
            rt_.dispatch(kname, Dim3{div_up(sp.N, 8u), div_up(T, 4u), 1u}, Dim3{32u, 8u, 1u},
                         sb, 8, &sp, sizeof(sp), 8);
        }
        rt_.barrier();
    } else {
        encode_linear(w.shared_gate, x, sc_.shared_gate.slice(), T);
        encode_linear(w.shared_up, x, sc_.shared_up.slice(), T);
        rt_.barrier();
        uint32_t cnt = T * I_sh;
        GpuSlice b[3] = {sc_.shared_gate.slice(), sc_.shared_up.slice(), sc_.shared_act.slice()};
        rt_.dispatch_threads("swiglu_mul", Dim3{cnt, 1, 1}, Dim3{std::min(256u, cnt), 1, 1},
                             b, 3, &cnt, sizeof(cnt), 3);
        rt_.barrier();
    }
    encode_linear(w.shared_down, sc_.shared_act.slice(), sc_.shared_out.slice(), T);
    rt_.barrier();
}

void Qwen4Model::encode_moe_router_and_shared(const MoeWeights& w, GpuSlice x, uint32_t T, int top_k,
                                              bool force_shared_down, bool& shared_down_done) {
    uint32_t E = w.router_gate.out_features;
    uint32_t K_top = static_cast<uint32_t>(top_k);
    uint32_t I_sh = static_cast<uint32_t>(cfg_.shared_expert_intermediate_size);
    auto is_pow2_gs = [](uint32_t gs) { return gs >= 32u && ((gs & (gs - 1u)) == 0u); };

    bool can_fuse_shared_gu = (T <= 8u) &&
                              (w.shared_gate.bits == 4u || w.shared_gate.bits == 8u) &&
                              w.shared_gate.bits == w.shared_up.bits &&
                              w.shared_gate.group_size == w.shared_up.group_size &&
                              w.shared_gate.scale_dt == w.shared_up.scale_dt &&
                              w.shared_gate.row_offset == 0u && w.shared_up.row_offset == 0u &&
                              is_pow2_gs(w.shared_gate.group_size) &&
                              (w.shared_gate.in_features % 32u == 0u);

    // Stage 1 (concurrent): router_gate || shared_expert_gate || shared gate/up (all read x!)
    encode_linear(w.router_gate, x, sc_.moe_logits.slice(), T);
    encode_linear(w.shared_expert_gate, x, sc_.shared_scale.slice(), T);
    if (can_fuse_shared_gu) {
        LinearParams sp{};
        sp.T = T;
        sp.K = w.shared_gate.in_features;
        sp.N = w.shared_gate.out_features;
        sp.bits = w.shared_gate.bits;
        sp.group_size = w.shared_gate.group_size;
        sp.weight_dt = w.shared_gate.weight_dt;
        sp.scale_dt = w.shared_gate.scale_dt;
        sp.packed_cols = w.shared_gate.packed_cols;
        sp.row_offset = 0u;
        sp.gs_shift = log2_pow2(w.shared_gate.group_size);
        GpuSlice sb[8] = {x,
                          w.shared_gate.weight, w.shared_gate.scales, w.shared_gate.biases,
                          w.shared_up.weight, w.shared_up.scales, w.shared_up.biases,
                          sc_.shared_act.slice()};
        if (T == 1u) {
            const char* kname = (sp.bits == 4u) ? "qmm_gate_up_swiglu_4bit_t1" : "qmm_gate_up_swiglu_8bit_t1";
            rt_.dispatch(kname, Dim3{div_up(sp.N, 8u), 1u, 1u}, Dim3{32u, 4u, 1u},
                         sb, 8, &sp, sizeof(sp), 8);
        } else {
            const char* kname = (sp.bits == 4u) ? "qmm_gate_up_swiglu_4bit_small_t" : "qmm_gate_up_swiglu_8bit_small_t";
            rt_.dispatch(kname, Dim3{div_up(sp.N, 8u), div_up(T, 4u), 1u}, Dim3{32u, 8u, 1u},
                         sb, 8, &sp, sizeof(sp), 8);
        }
    } else {
        encode_linear(w.shared_gate, x, sc_.shared_gate.slice(), T);
        encode_linear(w.shared_up, x, sc_.shared_up.slice(), T);
    }
    rt_.barrier();

    // Stage 2 (concurrent): router top-K || shared_down (for T<=8!) or shared swiglu_mul (for T>=9)
    MoeRouterParams rp{T, E, K_top, cfg_.norm_topk_prob ? 1u : 0u};
    {
        GpuSlice b[3] = {sc_.moe_logits.slice(), sc_.moe_ids.slice(), sc_.moe_weights.slice()};
        rt_.dispatch("moe_router_topk", Dim3{T, 1, 1}, Dim3{256, 1, 1}, b, 3, &rp, sizeof(rp), 3);
    }
    shared_down_done = false;
    if (can_fuse_shared_gu) {
        encode_linear(w.shared_down, sc_.shared_act.slice(), sc_.shared_out.slice(), T);
        shared_down_done = true;
    } else {
        uint32_t cnt = T * I_sh;
        GpuSlice b[3] = {sc_.shared_gate.slice(), sc_.shared_up.slice(), sc_.shared_act.slice()};
        rt_.dispatch_threads("swiglu_mul", Dim3{cnt, 1, 1}, Dim3{std::min(256u, cnt), 1, 1},
                             b, 3, &cnt, sizeof(cnt), 3);
    }
    rt_.barrier();

    if (force_shared_down && !shared_down_done) {
        encode_linear(w.shared_down, sc_.shared_act.slice(), sc_.shared_out.slice(), T);
        shared_down_done = true;
        rt_.barrier();
    }
}

void Qwen4Model::encode_moe_routed_and_reduce(const MoeWeights& w, GpuSlice ids_slice,
                                              GpuSlice x, GpuSlice out,
                                              uint32_t T, int top_k, bool shared_down_done,
                                              bool pregrouped_on_cpu) {
    uint32_t E = w.switch_gate.num_experts > 0 ? w.switch_gate.num_experts : w.router_gate.out_features;
    uint32_t K_top = static_cast<uint32_t>(top_k);
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t I_moe = static_cast<uint32_t>(cfg_.moe_intermediate_size);

    auto is_pow2_gs = [](uint32_t gs) { return gs >= 32u && ((gs & (gs - 1u)) == 0u); };
    auto can_fast_2bit = [&](const LinearWeight& mw) {
        return mw.bits == 2u && is_pow2_gs(mw.group_size) && (mw.in_features % 32u == 0u);
    };
    auto can_fast_3bit = [&](const LinearWeight& mw) {
        return mw.bits == 3u && is_pow2_gs(mw.group_size) && (mw.in_features % 32u == 0u);
    };
    auto can_fast_4bit = [&](const LinearWeight& mw) {
        return mw.bits == 4u && is_pow2_gs(mw.group_size) && (mw.in_features % 16u == 0u);
    };
    auto can_fast_8bit = [&](const LinearWeight& mw) {
        return mw.bits == 8u && is_pow2_gs(mw.group_size) && (mw.in_features % 16u == 0u);
    };
    auto can_fast_any = [&](const LinearWeight& mw) {
        return can_fast_2bit(mw) || can_fast_3bit(mw) || can_fast_4bit(mw) || can_fast_8bit(mw);
    };
    auto can_mma_low4 = [&](const LinearWeight& mw) {
        return (can_fast_4bit(mw) || can_fast_2bit(mw) || can_fast_3bit(mw)) && ((mw.in_features % 32u) == 0u);
    };
    bool can_fuse_4bit_gu = (can_fast_4bit(w.switch_gate) && can_fast_4bit(w.switch_up) &&
                             (w.switch_gate.in_features % 32u == 0u) &&
                             w.switch_gate.group_size == w.switch_up.group_size &&
                             w.switch_gate.scale_dt == w.switch_up.scale_dt);
    bool can_fuse_2bit_gu = (can_fast_2bit(w.switch_gate) && can_fast_2bit(w.switch_up) &&
                             w.switch_gate.group_size == w.switch_up.group_size &&
                             w.switch_gate.scale_dt == w.switch_up.scale_dt);
    bool can_fuse_3bit_gu = (can_fast_3bit(w.switch_gate) && can_fast_3bit(w.switch_up) &&
                             w.switch_gate.group_size == w.switch_up.group_size &&
                             w.switch_gate.scale_dt == w.switch_up.scale_dt);
    bool can_fuse_gu = can_fuse_4bit_gu || can_fuse_2bit_gu || can_fuse_3bit_gu;

    bool use_grouped = (T >= 2u && (pregrouped_on_cpu || E <= 512u)) &&
                       (can_fuse_gu || can_fast_any(w.switch_gate) ||
                        can_fast_any(w.switch_up) || can_fast_any(w.switch_down));
    bool use_moe_mma = use_grouped && (T >= 9u) && can_fuse_gu && can_mma_low4(w.switch_down);

    if (use_grouped && !pregrouped_on_cpu) {
        MoeGroupParams gp{T, E, K_top, 4u, use_moe_mma ? 5u : 0u, 16u,
                          div_up(I_moe, 4u), div_up(I_moe, 8u), div_up(D, 8u),
                          div_up(I_moe, 8u), div_up(I_moe, 16u), div_up(D, 16u),
                          div_up(I_moe, 32u), div_up(I_moe, 64u), div_up(D, 64u)};
        GpuSlice gb[10] = {ids_slice, sc_.moe_sorted_tk.slice(), sc_.moe_single_tk.slice(),
                           sc_.moe_tile_expert.slice(), sc_.moe_tile_offset.slice(), sc_.moe_tile_count.slice(),
                           sc_.moe_mma_tile_expert.slice(), sc_.moe_mma_tile_offset.slice(),
                           sc_.moe_mma_tile_count.slice(), sc_.moe_indirect_args.slice()};
        rt_.dispatch("moe_group_experts", Dim3{1u, 1u, 1u}, Dim3{256u, 1u, 1u},
                     gb, 10, &gp, sizeof(gp), 10);
        if (!shared_down_done) {
            encode_linear(w.shared_down, sc_.shared_act.slice(), sc_.shared_out.slice(), T);
            shared_down_done = true;
        }
        rt_.barrier();
    }

    auto single_gather_name = [&](const LinearWeight& mw) -> const char* {
        if (can_fast_4bit(mw)) return "moe_gather_4bit";
        if (can_fast_8bit(mw)) return "moe_gather_8bit";
        if (can_fast_2bit(mw)) return "moe_gather_2bit";
        return "moe_gather_3bit";
    };
    auto grouped_gather_name = [&](const LinearWeight& mw) -> const char* {
        if (can_fast_4bit(mw)) return "moe_gather_4bit_grouped";
        if (can_fast_8bit(mw)) return "moe_gather_8bit_grouped";
        if (can_fast_2bit(mw)) return "moe_gather_2bit_grouped";
        return "moe_gather_3bit_grouped";
    };
    auto mma_gather_name = [&](const LinearWeight& mw) -> const char* {
        if (can_fast_4bit(mw)) return "moe_gather_4bit_mma";
        if (can_fast_2bit(mw)) return "moe_gather_2bit_mma";
        return "moe_gather_3bit_mma";
    };

    auto dispatch_moe_proj = [&](const LinearWeight& mw, GpuSlice in_buf, GpuSlice out_buf,
                                 uint32_t x_per_exp, size_t single_ind_off, size_t multi_ind_off,
                                 size_t mma_ind_off) {
        uint32_t gs_shift = (mw.group_size > 0) ? log2_pow2(mw.group_size) : 6u;
        if (use_grouped && can_fast_any(mw)) {
            MoeLinearParams sp{T, K_top, mw.in_features, mw.out_features, mw.bits, mw.group_size,
                               mw.weight_dt, mw.scale_dt, mw.packed_cols, x_per_exp, gs_shift, 1u};
            GpuSlice sb[7] = {in_buf, ids_slice, mw.weight, mw.scales, mw.biases,
                              out_buf, sc_.moe_single_tk.slice()};
            rt_.dispatch_indirect(single_gather_name(mw), sc_.moe_indirect_args.slice(single_ind_off, 12),
                                  Dim3{32u, 2u, 1u}, sb, 7, &sp, sizeof(sp), 7);

            MoeLinearParams mp{T, K_top, mw.in_features, mw.out_features, mw.bits, mw.group_size,
                               mw.weight_dt, mw.scale_dt, mw.packed_cols, x_per_exp, gs_shift, 0u};
            GpuSlice mb[9] = {in_buf, sc_.moe_sorted_tk.slice(), sc_.moe_tile_expert.slice(),
                              sc_.moe_tile_offset.slice(), sc_.moe_tile_count.slice(),
                              mw.weight, mw.scales, mw.biases, out_buf};
            rt_.dispatch_indirect(grouped_gather_name(mw), sc_.moe_indirect_args.slice(multi_ind_off, 12),
                                  Dim3{32u, 8u, 1u}, mb, 9, &mp, sizeof(mp), 9);

            if (use_moe_mma && can_mma_low4(mw)) {
                GpuSlice ab[9] = {in_buf, sc_.moe_sorted_tk.slice(), sc_.moe_mma_tile_expert.slice(),
                                  sc_.moe_mma_tile_offset.slice(), sc_.moe_mma_tile_count.slice(),
                                  mw.weight, mw.scales, mw.biases, out_buf};
                rt_.dispatch_indirect(mma_gather_name(mw), sc_.moe_indirect_args.slice(mma_ind_off, 12),
                                      Dim3{256u, 1u, 1u}, ab, 9, &mp, sizeof(mp), 9);
            }
            return;
        }
        MoeLinearParams mp{T, K_top, mw.in_features, mw.out_features, mw.bits, mw.group_size,
                           mw.weight_dt, mw.scale_dt, mw.packed_cols, x_per_exp, gs_shift, 0u};
        if (can_fast_any(mw)) {
            GpuSlice b[7] = {in_buf, ids_slice, mw.weight, mw.scales, mw.biases,
                             out_buf, sc_.moe_single_tk.slice()};
            rt_.dispatch(single_gather_name(mw), Dim3{div_up(mw.out_features, 8u), T * K_top, 1u},
                         Dim3{32u, 2u, 1u}, b, 7, &mp, sizeof(mp), 7);
        } else {
            GpuSlice b[6] = {in_buf, ids_slice, mw.weight, mw.scales, mw.biases, out_buf};
            rt_.dispatch("moe_gather_generic", Dim3{div_up(mw.out_features, 4u), T * K_top, 1u},
                         Dim3{32u, 4u, 1u}, b, 6, &mp, sizeof(mp), 6);
        }
    };

    if (!shared_down_done) {
        encode_linear(w.shared_down, sc_.shared_act.slice(), sc_.shared_out.slice(), T);
        shared_down_done = true;
    }
    if (can_fuse_gu) {
        const auto& mw = w.switch_gate;
        const char* sk = can_fuse_4bit_gu ? "moe_gate_up_swiglu_4bit"
                         : (can_fuse_2bit_gu ? "moe_gate_up_swiglu_2bit" : "moe_gate_up_swiglu_3bit");
        const char* gk = can_fuse_4bit_gu ? "moe_gate_up_swiglu_4bit_grouped"
                         : (can_fuse_2bit_gu ? "moe_gate_up_swiglu_2bit_grouped" : "moe_gate_up_swiglu_3bit_grouped");
        const char* ak = can_fuse_4bit_gu ? "moe_gate_up_swiglu_4bit_mma"
                         : (can_fuse_2bit_gu ? "moe_gate_up_swiglu_2bit_mma" : "moe_gate_up_swiglu_3bit_mma");
        if (use_grouped) {
            MoeLinearParams sp{T, K_top, mw.in_features, mw.out_features, mw.bits, mw.group_size,
                               mw.weight_dt, mw.scale_dt, mw.packed_cols, 0u, log2_pow2(mw.group_size), 1u};
            GpuSlice sb[10] = {x, ids_slice,
                               w.switch_gate.weight, w.switch_gate.scales, w.switch_gate.biases,
                               w.switch_up.weight, w.switch_up.scales, w.switch_up.biases,
                               sc_.moe_act.slice(), sc_.moe_single_tk.slice()};
            rt_.dispatch_indirect(sk, sc_.moe_indirect_args.slice(0, 12),
                                  Dim3{32u, 2u, 1u}, sb, 10, &sp, sizeof(sp), 10);

            MoeLinearParams mp{T, K_top, mw.in_features, mw.out_features, mw.bits, mw.group_size,
                               mw.weight_dt, mw.scale_dt, mw.packed_cols, 0u, log2_pow2(mw.group_size), 0u};
            GpuSlice mb[12] = {x, sc_.moe_sorted_tk.slice(), sc_.moe_tile_expert.slice(),
                               sc_.moe_tile_offset.slice(), sc_.moe_tile_count.slice(),
                               w.switch_gate.weight, w.switch_gate.scales, w.switch_gate.biases,
                               w.switch_up.weight, w.switch_up.scales, w.switch_up.biases,
                               sc_.moe_act.slice()};
            rt_.dispatch_indirect(gk, sc_.moe_indirect_args.slice(48, 12),
                                  Dim3{32u, 8u, 1u}, mb, 12, &mp, sizeof(mp), 12);

            if (use_moe_mma) {
                GpuSlice ab[12] = {x, sc_.moe_sorted_tk.slice(), sc_.moe_mma_tile_expert.slice(),
                                   sc_.moe_mma_tile_offset.slice(), sc_.moe_mma_tile_count.slice(),
                                   w.switch_gate.weight, w.switch_gate.scales, w.switch_gate.biases,
                                   w.switch_up.weight, w.switch_up.scales, w.switch_up.biases,
                                   sc_.moe_act.slice()};
                rt_.dispatch_indirect(ak, sc_.moe_indirect_args.slice(96, 12),
                                      Dim3{128u, 1u, 1u}, ab, 12, &mp, sizeof(mp), 12);
            }
        } else {
            MoeLinearParams mp{T, K_top, mw.in_features, mw.out_features, mw.bits, mw.group_size,
                               mw.weight_dt, mw.scale_dt, mw.packed_cols, 0u, log2_pow2(mw.group_size), 0u};
            GpuSlice b[10] = {x, ids_slice,
                              w.switch_gate.weight, w.switch_gate.scales, w.switch_gate.biases,
                              w.switch_up.weight, w.switch_up.scales, w.switch_up.biases,
                              sc_.moe_act.slice(), sc_.moe_single_tk.slice()};
            rt_.dispatch(sk, Dim3{div_up(mw.out_features, 4u), T * K_top, 1u},
                         Dim3{32u, 2u, 1u}, b, 10, &mp, sizeof(mp), 10);
        }
        rt_.barrier();
    } else {
        dispatch_moe_proj(w.switch_gate, x, sc_.moe_gate.slice(), 0u, 16u, 64u, 112u);
        dispatch_moe_proj(w.switch_up, x, sc_.moe_up.slice(), 0u, 16u, 64u, 112u);
        rt_.barrier();
        uint32_t cnt = T * K_top * I_moe;
        GpuSlice b[3] = {sc_.moe_gate.slice(), sc_.moe_up.slice(), sc_.moe_act.slice()};
        rt_.dispatch_threads("swiglu_mul", Dim3{cnt, 1, 1}, Dim3{std::min(256u, cnt), 1, 1},
                             b, 3, &cnt, sizeof(cnt), 3);
        rt_.barrier();
    }

    dispatch_moe_proj(w.switch_down, sc_.moe_act.slice(), sc_.moe_down.slice(), 1u, 32u, 80u, 128u);
    rt_.barrier();

    MoeReduceParams rdp{T, K_top, D};
    {
        GpuSlice b[5] = {sc_.moe_down.slice(), sc_.moe_weights.slice(), sc_.shared_out.slice(),
                         sc_.shared_scale.slice(), out};
        if ((D & 3u) == 0u) {
            uint32_t D4 = D >> 2;
            rt_.dispatch_threads("moe_weighted_sum_add_shared_vec4", Dim3{D4, T, 1},
                                 Dim3{std::min(256u, D4), 1, 1}, b, 5, &rdp, sizeof(rdp), 5);
        } else {
            rt_.dispatch_threads("moe_weighted_sum_add_shared", Dim3{D, T, 1},
                                 Dim3{std::min(256u, D), 1, 1}, b, 5, &rdp, sizeof(rdp), 5);
        }
    }
    rt_.barrier();
}

MoeWeights Qwen4Model::stage_ssd_moe_experts(int layer_idx, const MoeWeights& w, uint32_t T, int top_k,
                                             bool& pregrouped_on_cpu,
                                             const std::function<void()>& on_before_ssd_io) {
    uint32_t E = w.switch_gate.num_experts;
    uint32_t K_top = static_cast<uint32_t>(top_k);
    uint32_t M = T * K_top;
    const auto* raw_ids = static_cast<const int32_t*>(sc_.moe_ids.contents());
    auto* local_ids = static_cast<int32_t*>(sc_.moe_local_ids.contents());

    // Build ascending unique active-expert list + counts in O(M + E) on L1 CPU stack!
    std::vector<int32_t> e_to_u(static_cast<size_t>(E), -1);
    std::vector<uint32_t> e_cnt(static_cast<size_t>(E), 0u);
    for (uint32_t tk = 0; tk < M; ++tk) {
        int32_t eid = raw_ids[tk];
        if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
            ++e_cnt[static_cast<size_t>(eid)];
        }
    }
    std::vector<uint32_t> uniq_e;
    uniq_e.reserve(std::min<size_t>(E, M));
    for (uint32_t e = 0; e < E; ++e) {
        if (e_cnt[e] > 0u) {
            e_to_u[e] = static_cast<int32_t>(uniq_e.size());
            uniq_e.push_back(e);
        }
    }

    const size_t U = uniq_e.size();
    const auto& pool = ssd_gpu_pools_.at(static_cast<size_t>(w.ssd_pool_id));
    std::vector<uint32_t> slots(U, 0u);
    moe_streamer_->resolve_gpu_pool_experts(
        pool.streamer_pool_id, layer_idx, w.ssd_gate, w.ssd_up, w.ssd_down,
        uniq_e.data(), U, slots.data(), on_before_ssd_io);

    for (uint32_t tk = 0; tk < M; ++tk) {
        int32_t eid = raw_ids[tk];
        int32_t ui = (eid >= 0 && static_cast<uint32_t>(eid) < E) ? e_to_u[static_cast<size_t>(eid)] : -1;
        local_ids[tk] = (ui >= 0) ? static_cast<int32_t>(slots[static_cast<size_t>(ui)]) : 0;
    }

    auto is_pow2_gs = [](uint32_t gs) { return gs >= 32u && ((gs & (gs - 1u)) == 0u); };
    auto can_fast_2bit = [&](const LinearWeight& mw) { return mw.bits == 2u && is_pow2_gs(mw.group_size) && (mw.in_features % 32u == 0u); };
    auto can_fast_3bit = [&](const LinearWeight& mw) { return mw.bits == 3u && is_pow2_gs(mw.group_size) && (mw.in_features % 32u == 0u); };
    auto can_fast_4bit = [&](const LinearWeight& mw) { return mw.bits == 4u && is_pow2_gs(mw.group_size) && (mw.in_features % 16u == 0u); };
    auto can_fast_8bit = [&](const LinearWeight& mw) { return mw.bits == 8u && is_pow2_gs(mw.group_size) && (mw.in_features % 16u == 0u); };
    auto can_fast_any = [&](const LinearWeight& mw) { return can_fast_2bit(mw) || can_fast_3bit(mw) || can_fast_4bit(mw) || can_fast_8bit(mw); };
    auto can_mma_low4 = [&](const LinearWeight& mw) { return (can_fast_4bit(mw) || can_fast_2bit(mw) || can_fast_3bit(mw)) && ((mw.in_features % 32u) == 0u); };
    bool can_fuse_gu = ((can_fast_4bit(w.switch_gate) && can_fast_4bit(w.switch_up) && (w.switch_gate.in_features % 32u == 0u)) ||
                        (can_fast_2bit(w.switch_gate) && can_fast_2bit(w.switch_up)) ||
                        (can_fast_3bit(w.switch_gate) && can_fast_3bit(w.switch_up))) &&
                       w.switch_gate.group_size == w.switch_up.group_size &&
                       w.switch_gate.scale_dt == w.switch_up.scale_dt;

    pregrouped_on_cpu = false;
    if (T >= 2u && (can_fuse_gu || can_fast_any(w.switch_gate) || can_fast_any(w.switch_up) || can_fast_any(w.switch_down))) {
        pregrouped_on_cpu = true;
        bool use_moe_mma = (T >= 9u) && can_fuse_gu && can_mma_low4(w.switch_down);
        uint32_t mma_min = use_moe_mma ? 5u : 0u;

        std::vector<uint32_t> u_start(U, 0u), u_cur(U, 0u);
        uint32_t cur_off = 0u;
        for (size_t u = 0; u < U; ++u) {
            u_start[u] = cur_off;
            u_cur[u] = cur_off;
            cur_off += e_cnt[uniq_e[u]];
        }
        auto* sorted_tk = static_cast<uint32_t*>(sc_.moe_sorted_tk.contents());
        for (uint32_t tk = 0; tk < M; ++tk) {
            int32_t eid = raw_ids[tk];
            if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                int32_t ui = e_to_u[static_cast<size_t>(eid)];
                if (ui >= 0) sorted_tk[u_cur[static_cast<size_t>(ui)]++] = tk;
            }
        }

        auto* single_tk = static_cast<uint32_t*>(sc_.moe_single_tk.contents());
        auto* tile_exp = static_cast<uint32_t*>(sc_.moe_tile_expert.contents());
        auto* tile_off = static_cast<uint32_t*>(sc_.moe_tile_offset.contents());
        auto* tile_cnt = static_cast<uint32_t*>(sc_.moe_tile_count.contents());
        auto* mma_exp = static_cast<uint32_t*>(sc_.moe_mma_tile_expert.contents());
        auto* mma_off = static_cast<uint32_t*>(sc_.moe_mma_tile_offset.contents());
        auto* mma_cnt = static_cast<uint32_t*>(sc_.moe_mma_tile_count.contents());
        auto* ind = static_cast<uint32_t*>(sc_.moe_indirect_args.contents());

        uint32_t num_single = 0u, num_multi = 0u, num_mma = 0u;
        for (size_t u = 0; u < U; ++u) {
            uint32_t rem = e_cnt[uniq_e[u]];
            uint32_t sub_off = u_start[u];
            uint32_t slot = slots[u];
            if (mma_min > 0u) {
                while (rem >= mma_min) {
                    uint32_t take = std::min(rem, 16u);
                    mma_exp[num_mma] = slot;
                    mma_off[num_mma] = sub_off;
                    mma_cnt[num_mma] = take;
                    ++num_mma;
                    sub_off += take;
                    rem -= take;
                }
            }
            while (rem >= 2u) {
                uint32_t take = std::min(rem, 4u);
                tile_exp[num_multi] = slot;
                tile_off[num_multi] = sub_off;
                tile_cnt[num_multi] = take;
                ++num_multi;
                sub_off += take;
                rem -= take;
            }
            if (rem == 1u) {
                single_tk[num_single++] = sorted_tk[sub_off];
            }
        }

        uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
        uint32_t I_moe = static_cast<uint32_t>(cfg_.moe_intermediate_size);
        ind[0]  = div_up(I_moe, 4u);  ind[1]  = num_single; ind[2]  = 1u; ind[3]  = 0u;
        ind[4]  = div_up(I_moe, 8u);  ind[5]  = num_single; ind[6]  = 1u; ind[7]  = 0u;
        ind[8]  = div_up(D, 8u);      ind[9]  = num_single; ind[10] = 1u; ind[11] = 0u;
        ind[12] = div_up(I_moe, 8u);  ind[13] = num_multi;  ind[14] = 1u; ind[15] = 0u;
        ind[16] = div_up(I_moe, 16u); ind[17] = num_multi;  ind[18] = 1u; ind[19] = 0u;
        ind[20] = div_up(D, 16u);     ind[21] = num_multi;  ind[22] = 1u; ind[23] = 0u;
        ind[24] = div_up(I_moe, 32u); ind[25] = num_mma;    ind[26] = 1u; ind[27] = 0u;
        ind[28] = div_up(I_moe, 64u); ind[29] = num_mma;    ind[30] = 1u; ind[31] = 0u;
        ind[32] = div_up(D, 64u);     ind[33] = num_mma;    ind[34] = 1u; ind[35] = 0u;
    }

    MoeWeights staged = w;
    staged.ssd_offload = false;
    uint32_t uSlots = static_cast<uint32_t>(pool.num_slots);
    staged.router_gate.out_features = uSlots;
    staged.switch_gate.num_experts = uSlots;
    staged.switch_gate.weight = pool.gate_w.slice();
    staged.switch_gate.scales = pool.gate_s.slice();
    staged.switch_gate.biases = pool.gate_b.slice();
    staged.switch_up.num_experts = uSlots;
    staged.switch_up.weight = pool.up_w.slice();
    staged.switch_up.scales = pool.up_s.slice();
    staged.switch_up.biases = pool.up_b.slice();
    staged.switch_down.num_experts = uSlots;
    staged.switch_down.weight = pool.down_w.slice();
    staged.switch_down.scales = pool.down_s.slice();
    staged.switch_down.biases = pool.down_b.slice();
    return staged;
}

void Qwen4Model::encode_moe(const MoeWeights& w, GpuSlice x, GpuSlice out, uint32_t T, int top_k) {
    bool shared_down_done = false;
    encode_moe_router_and_shared(w, x, T, top_k, /*force_shared_down=*/false, shared_down_done);
    encode_moe_routed_and_reduce(w, sc_.moe_ids.slice(), x, out, T, top_k, shared_down_done);
}

// ============================================================================
// Full Backbone Forward Pass (Single Uninterrupted Metal Command Buffer!)
// ============================================================================

ForwardResult Qwen4Model::forward(const int32_t* tokens,
                                  int T,
                                  SequenceState& st,
                                  bool compute_all_logits,
                                  bool capture_verify_snapshots,
                                  bool compute_gpu_argmax,
                                  int stop_after_layers,
                                  bool compute_logits) {
    if (T <= 0) throw std::runtime_error("forward called with T <= 0");
    if (capture_verify_snapshots && T > st.max_verify_steps) {
        throw std::runtime_error("verify window T exceeds SequenceState::max_verify_steps");
    }

    int max_needed_blocks = (st.num_tokens + T) / cfg_.indexer_compress_ratio + 4;
    ensure_scratch(T, max_needed_blocks);

    // 1. CPU pre-stage: upload token IDs & gather SSD-offloaded PLE N-gram rows BEFORE GPU batch starts!
    //    Because PLE depends ONLY on input_ids + ple_history, doing this upfront lets ALL 40 layers
    //    run in ONE uninterrupted Metal command buffer with ZERO GPU-CPU stalls!
    std::memcpy(sc_.token_ids.contents(), tokens, static_cast<size_t>(T) * sizeof(int32_t));

    std::vector<std::vector<float>> ple_gathered(st.ple.size());
    for (size_t pi = 0; pi < st.ple.size(); ++pi) {
        auto& ps = st.ple[pi];
        int lidx = ps.layer_idx;
        if (stop_after_layers > 0 && lidx >= stop_after_layers) continue;

        if (capture_verify_snapshots) {
            ps.saved_history = ps.history;
            ps.saved_input_ids.assign(tokens, tokens + T);
            size_t n_floats = ps.conv_state.nbytes() / sizeof(float);
            ps.saved_conv_state.resize(n_floats);
            std::memcpy(ps.saved_conv_state.data(), ps.conv_state.contents(), ps.conv_state.nbytes());
        }

        std::vector<int64_t> next_hist;
        layers_[lidx].ple.table->gather(ps.history, tokens, T, ple_gathered[pi], next_hist);
        ps.history = std::move(next_hist);
    }

    // If verifying, snapshot QSA pre-verify lengths and GDN pre-verify conv_state upfront (zero allocs!).
    size_t gdn_conv_rows = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1);
    size_t gdn_conv_dim = static_cast<size_t>(cfg_.gdn_conv_dim());
    if (capture_verify_snapshots) {
        for (auto& qs : st.qsa) qs.saved_seq_len = qs.seq_len;
        for (auto& gs : st.gdn) {
            gs.saved_conv_prefix.resize((gdn_conv_rows + static_cast<size_t>(T)) * gdn_conv_dim);
            std::memcpy(gs.saved_conv_prefix.data(), gs.conv_state.contents(),
                        gdn_conv_rows * gdn_conv_dim * sizeof(float));
        }
    }

    // Copy gathered PLE embeddings for layer 1 (or single PLE layer) into GPU buffer before batch.
    // If multiple PLE layers exist, allocate per-layer upload buffers; for Qwen4-35B-A3B there is 1.
    std::vector<GpuBuffer> extra_ple_bufs;
    if (st.ple.size() == 1 && !ple_gathered[0].empty()) {
        std::memcpy(sc_.ple_embeds.contents(), ple_gathered[0].data(),
                    ple_gathered[0].size() * sizeof(float));
    } else if (st.ple.size() > 1) {
        for (size_t pi = 0; pi < st.ple.size(); ++pi) {
            extra_ple_bufs.push_back(rt_.alloc_with_data(
                ple_gathered[pi].data(), ple_gathered[pi].size() * sizeof(float)));
        }
    }

    // 2. Encode entire model in ONE Metal command buffer!
    rt_.begin_batch();

    uint32_t uT = static_cast<uint32_t>(T);
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t HC = static_cast<uint32_t>(cfg_.hc_count);

    // Embed lookup + tile across hc_count streams -> sc_.H [T, HC * D]
    {
        EmbedParams ep{uT, D, HC, embed_tokens_.bits, embed_tokens_.group_size,
                       embed_tokens_.weight_dt, embed_tokens_.scale_dt, embed_tokens_.packed_cols};
        GpuSlice b[5] = {sc_.token_ids.slice(), embed_tokens_.weight, embed_tokens_.scales,
                         embed_tokens_.biases, sc_.H.slice()};
        rt_.dispatch_threads("embed_lookup", Dim3{D, uT, 1}, Dim3{std::min(256u, D), 1, 1},
                             b, 5, &ep, sizeof(ep), 5);
    }
    rt_.barrier();

    int n_layers = (stop_after_layers > 0 && stop_after_layers < cfg_.num_hidden_layers)
                       ? stop_after_layers
                       : cfg_.num_hidden_layers;

    size_t gdn_idx = 0;
    size_t qsa_idx = 0;
    size_t ple_idx = 0;
    int layers_in_batch = 0;
    const bool will_exit_early = ((stop_after_layers > 0 && stop_after_layers < cfg_.num_hidden_layers) || !compute_logits);
    bool normed_ready = false;

    for (int i = 0; i < n_layers; ++i) {
        const auto& L = layers_[i];
        if (L.has_ple) {
            if (st.ple.size() > 1) {
                rt_.copy_buffer(extra_ple_bufs[ple_idx].slice(), sc_.ple_embeds.slice(),
                                extra_ple_bufs[ple_idx].nbytes());
                rt_.barrier();
            }
            encode_ple_gpu(L.ple, st.ple[ple_idx], sc_.H.slice(), uT);
            if (capture_verify_snapshots && st.ple[ple_idx].verify_norm_buf.valid()) {
                rt_.copy_buffer(sc_.ple_normed.slice(), st.ple[ple_idx].verify_norm_buf.slice(),
                                size_t(T) * HC * D * sizeof(float));
            }
            ++ple_idx;
            normed_ready = false;
        }

        // Attention sublayer (GDN or QSA)
        encode_hc_mix(L.attn_hc, sc_.H.slice(), sc_.mixed.slice(), sc_.hc_inj.slice(), uT, normed_ready);
        if (L.is_linear) {
            encode_gdn(L.gdn, st.gdn[gdn_idx], sc_.mixed.slice(), sc_.branch.slice(), uT, capture_verify_snapshots);
            if (capture_verify_snapshots && st.gdn[gdn_idx].verify_qkv_buf.valid()) {
                rt_.copy_buffer(sc_.gdn_qkv.slice(), st.gdn[gdn_idx].verify_qkv_buf.slice(),
                                size_t(T) * gdn_conv_dim * sizeof(float));
            }
            ++gdn_idx;
        } else {
            encode_qsa(L.qsa, st.qsa[qsa_idx], sc_.mixed.slice(), sc_.branch.slice(), uT, cfg_.rope_theta);
            ++qsa_idx;
        }
        // Always fuse attn residual write + mlp_hc RMSNorm (saves 40 barriers + 40 DRAM round-trips!)
        encode_hc_write_and_norm(sc_.H.slice(), sc_.branch.slice(), sc_.hc_inj.slice(),
                                 L.mlp_hc.hc_norm_gamma.slice(), uT);

        // MoE sublayer (Unified-Memory resident MoE OR Zero-Copy GPU Pool + Async Shared/SSD Overlap!)
        encode_hc_mix(L.mlp_hc, sc_.H.slice(), sc_.mixed.slice(), sc_.hc_inj.slice(), uT, /*skip_norm=*/true);
        if (L.moe.ssd_offload) {
            encode_moe_router_only(L.moe, sc_.mixed.slice(), uT, cfg_.num_experts_per_tok);
            rt_.end_batch_and_wait();
            layers_in_batch = 0;

            bool pregrouped = false;
            bool shared_launched_async = false;
            MoeWeights staged = stage_ssd_moe_experts(
                i, L.moe, uT, cfg_.num_experts_per_tok, pregrouped,
                [&]() {
                    // Overlap Shared Expert execution on GPU in parallel with NVMe F_NOCACHE pread()!
                    rt_.begin_batch();
                    encode_moe_shared_only(L.moe, sc_.mixed.slice(), uT);
                    rt_.end_batch_async();
                    shared_launched_async = true;
                });

            rt_.begin_batch();
            if (!shared_launched_async) {
                // 100% cache hit: run Shared Expert inside the same command buffer (0 extra commit overhead!)
                encode_moe_shared_only(L.moe, sc_.mixed.slice(), uT);
            }
            encode_moe_routed_and_reduce(staged, sc_.moe_local_ids.slice(),
                                         sc_.mixed.slice(), sc_.branch.slice(), uT,
                                         cfg_.num_experts_per_tok, /*shared_down_done=*/true, pregrouped);
        } else {
            encode_moe(L.moe, sc_.mixed.slice(), sc_.branch.slice(), uT, cfg_.num_experts_per_tok);
            ++layers_in_batch;
        }

        if (i + 1 < n_layers && !layers_[i + 1].has_ple) {
            encode_hc_write_and_norm(sc_.H.slice(), sc_.branch.slice(), sc_.hc_inj.slice(),
                                     layers_[i + 1].attn_hc.hc_norm_gamma.slice(), uT);
            normed_ready = true;
        } else if (i + 1 == n_layers && !will_exit_early) {
            encode_hc_write_and_norm(sc_.H.slice(), sc_.branch.slice(), sc_.hc_inj.slice(),
                                     final_mixer_.hc_norm_gamma.slice(), uT);
            normed_ready = true;
        } else {
            encode_hc_write(sc_.H.slice(), sc_.branch.slice(), sc_.hc_inj.slice(), uT);
            normed_ready = false;
        }

        if (effective_cmd_layers_ > 0 && layers_in_batch >= effective_cmd_layers_ &&
            (i + 1 < n_layers || compute_logits)) {
            rt_.end_batch_and_wait();
            rt_.begin_batch();
            layers_in_batch = 0;
        }
    }

    ForwardResult res;
    if (will_exit_early) {
        rt_.end_batch_and_wait();
        st.num_tokens += T;
        res.pre_mixer_H = static_cast<const float*>(sc_.H.contents());
        return res;
    }

    // Final Hyper-Connection mixer -> [T, D] (does not modify sc_.H, so sc_.H stays valid as pre_mixer_H!)
    encode_hc_mix(final_mixer_, sc_.H.slice(), sc_.mixed.slice(), sc_.hc_inj.slice(), uT, normed_ready);

    // LM Head: run on all T rows (MTP verify) OR only the last row (prefill / single-token decode)!
    int logits_rows = compute_all_logits ? T : 1;
    GpuSlice lm_in = compute_all_logits
                         ? sc_.mixed.slice()
                         : sc_.mixed.slice(size_t(T - 1) * D * sizeof(float), size_t(D) * sizeof(float));
    encode_linear(lm_head_, lm_in, sc_.logits.slice(), static_cast<uint32_t>(logits_rows));

    if (compute_gpu_argmax) {
        rt_.barrier();
        encode_argmax_rows(sc_.logits.slice(), sc_.argmax_ids.slice(),
                           static_cast<uint32_t>(cfg_.vocab_size), static_cast<uint32_t>(logits_rows));
    }

    rt_.end_batch_and_wait();
    st.num_tokens += T;

    // Copy captured verify conv inputs out of pre-allocated GPU buffers for rollback if needed.
    if (capture_verify_snapshots) {
        for (size_t gi = 0; gi < st.gdn.size(); ++gi) {
            if (st.gdn[gi].verify_qkv_buf.valid()) {
                std::memcpy(st.gdn[gi].saved_conv_prefix.data() + gdn_conv_rows * gdn_conv_dim,
                            st.gdn[gi].verify_qkv_buf.contents(),
                            size_t(T) * gdn_conv_dim * sizeof(float));
            }
        }
        for (size_t pi = 0; pi < st.ple.size(); ++pi) {
            if (st.ple[pi].verify_norm_buf.valid()) {
                size_t n_f = static_cast<size_t>(T) * HC * D;
                st.ple[pi].saved_conv_inputs.resize(n_f);
                std::memcpy(st.ple[pi].saved_conv_inputs.data(),
                            st.ple[pi].verify_norm_buf.contents(),
                            n_f * sizeof(float));
            }
        }
    }

    res.logits = static_cast<const float*>(sc_.logits.contents());
    res.pre_mixer_H = static_cast<const float*>(sc_.H.contents());
    res.logits_rows = logits_rows;
    if (compute_gpu_argmax) {
        const auto* ids = static_cast<const int32_t*>(sc_.argmax_ids.contents());
        res.argmax_tokens.assign(ids, ids + logits_rows);
        res.argmax_token = ids[logits_rows - 1];
    }
    return res;
}

// ============================================================================
// Lightning MTP 1-Layer Draft Head Forward Pass
// ============================================================================

void Qwen4Model::encode_mtp_step(GpuSlice token_ids, GpuSlice H_io, uint32_t uT, SequenceState& st,
                                 bool compute_logits, GpuSlice argmax_dst) {
    uint32_t D = static_cast<uint32_t>(cfg_.hidden_size);
    uint32_t HC = static_cast<uint32_t>(cfg_.hc_count);
    uint32_t HC_D = HC * D;

    // 1. Token embedding lookup (hc_count = 1 -> [T, D]) || hidden RMSNorm (independent!)
    {
        EmbedParams ep{uT, D, 1u, embed_tokens_.bits, embed_tokens_.group_size,
                       embed_tokens_.weight_dt, embed_tokens_.scale_dt, embed_tokens_.packed_cols};
        GpuSlice b[5] = {token_ids, embed_tokens_.weight, embed_tokens_.scales,
                         embed_tokens_.biases, sc_.mtp_embed.slice()};
        rt_.dispatch_threads("embed_lookup", Dim3{D, uT, 1}, Dim3{std::min(256u, D), 1, 1},
                             b, 5, &ep, sizeof(ep), 5);
    }
    encode_rmsnorm(H_io, mtp_.pre_fc_norm_hidden_gamma.slice(),
                   sc_.mtp_hid_norm.slice(), uT, HC_D, HC_D);
    rt_.barrier();

    // 2. Embed RMSNorm || fc_hidden (concurrent!) -> fc_embedding -> fuse_add
    encode_rmsnorm(sc_.mtp_embed.slice(), mtp_.pre_fc_norm_embed_gamma.slice(),
                   sc_.mtp_embed_norm.slice(), uT, D, D);
    encode_linear(mtp_.fc_hidden, sc_.mtp_hid_norm.slice(), sc_.mtp_proj_hid.slice(), uT * HC);
    rt_.barrier();
    encode_linear(mtp_.fc_embedding, sc_.mtp_embed_norm.slice(), sc_.mtp_proj_embed.slice(), uT);
    rt_.barrier();

    {
        struct MtpFuseNormParams { uint32_t rows, hc_count, D; float eps; };
        MtpFuseNormParams fp{uT * HC, HC, D, cfg_.rms_norm_eps};
        GpuSlice b[5] = {sc_.mtp_proj_embed.slice(), sc_.mtp_proj_hid.slice(), H_io,
                         mtp_.layer.attn_hc.hc_norm_gamma.slice(), sc_.hc_normed.slice()};
        rt_.dispatch("mtp_fuse_add_and_rmsnorm", Dim3{uT * HC, 1u, 1u}, Dim3{256u, 1u, 1u},
                     b, 5, &fp, sizeof(fp), 5);
    }
    rt_.barrier();

    // 3. Single QSA + MoE decoder layer (all 3 RMSNorms fused!)
    encode_hc_mix(mtp_.layer.attn_hc, H_io, sc_.mixed.slice(), sc_.hc_inj.slice(), uT, /*skip_norm=*/true);
    encode_qsa(mtp_.layer.qsa, st.mtp_qsa, sc_.mixed.slice(), sc_.branch.slice(), uT, cfg_.mtp_rope_theta);
    encode_hc_write_and_norm(H_io, sc_.branch.slice(), sc_.hc_inj.slice(),
                             mtp_.layer.mlp_hc.hc_norm_gamma.slice(), uT);

    encode_hc_mix(mtp_.layer.mlp_hc, H_io, sc_.mixed.slice(), sc_.hc_inj.slice(), uT, /*skip_norm=*/true);
    int mtp_topk = cfg_.mtp_num_experts_per_tok > 0 ? cfg_.mtp_num_experts_per_tok : cfg_.num_experts_per_tok;
    encode_moe(mtp_.layer.moe, sc_.mixed.slice(), sc_.branch.slice(), uT, mtp_topk);
    if (compute_logits) {
        encode_hc_write_and_norm(H_io, sc_.branch.slice(), sc_.hc_inj.slice(),
                                 mtp_.mixer.hc_norm_gamma.slice(), uT);
        encode_hc_mix(mtp_.mixer, H_io, sc_.mixed.slice(), sc_.hc_inj.slice(), uT, /*skip_norm=*/true);
        GpuSlice lm_in = sc_.mixed.slice(size_t(uT - 1u) * D * sizeof(float), size_t(D) * sizeof(float));
        encode_linear(lm_head_, lm_in, sc_.logits.slice(), 1u);
        if (argmax_dst.valid()) {
            rt_.barrier();
            encode_argmax_rows(sc_.logits.slice(), argmax_dst, static_cast<uint32_t>(cfg_.vocab_size), 1u);
        }
    } else {
        encode_hc_write(H_io, sc_.branch.slice(), sc_.hc_inj.slice(), uT);
    }
}

ForwardResult Qwen4Model::mtp_forward(const float* hidden_H,
                                      const int32_t* next_tokens,
                                      int T,
                                      SequenceState& st,
                                      bool compute_logits,
                                      bool compute_gpu_argmax,
                                      std::vector<float>* out_h_mtp) {
    if (!mtp_.loaded) throw std::runtime_error("mtp_forward called but MTP head is not loaded");
    int max_needed_blocks = (st.mtp_qsa.seq_len + T) / cfg_.indexer_compress_ratio + 4;
    ensure_scratch(T, max_needed_blocks);

    uint32_t uT = static_cast<uint32_t>(T);
    uint32_t HC_D = static_cast<uint32_t>(cfg_.hc_count * cfg_.hidden_size);

    std::memcpy(sc_.token_ids.contents(), next_tokens, size_t(T) * sizeof(int32_t));
    std::memcpy(sc_.H.contents(), hidden_H, size_t(T) * HC_D * sizeof(float));

    rt_.begin_batch();
    GpuSlice argmax_dst = compute_gpu_argmax ? sc_.argmax_ids.slice(0, sizeof(int32_t)) : GpuSlice{};
    encode_mtp_step(sc_.token_ids.slice(), sc_.H.slice(), uT, st, compute_logits, argmax_dst);
    rt_.end_batch_and_wait();

    if (out_h_mtp) {
        out_h_mtp->resize(size_t(T) * HC_D);
        std::memcpy(out_h_mtp->data(), sc_.H.contents(), size_t(T) * HC_D * sizeof(float));
    }

    ForwardResult res;
    res.pre_mixer_H = static_cast<const float*>(sc_.H.contents());
    if (compute_logits) {
        res.logits = static_cast<const float*>(sc_.logits.contents());
        res.logits_rows = 1;
        if (compute_gpu_argmax) {
            res.argmax_token = static_cast<const int32_t*>(sc_.argmax_ids.contents())[0];
            res.argmax_tokens = {res.argmax_token};
        }
    }
    return res;
}

std::vector<int32_t> Qwen4Model::mtp_draft_greedy(const float* fold_H,
                                                  const int32_t* fold_toks,
                                                  int fold_T,
                                                  int depth,
                                                  SequenceState& st) {
    if (!mtp_.loaded) throw std::runtime_error("mtp_draft_greedy called but MTP head is not loaded");
    if (depth <= 0 || fold_T <= 0) return {};
    int max_needed_blocks = (st.mtp_qsa.seq_len + fold_T + depth) / cfg_.indexer_compress_ratio + 4;
    ensure_scratch(std::max(fold_T, depth), max_needed_blocks);

    uint32_t HC_D = static_cast<uint32_t>(cfg_.hc_count * cfg_.hidden_size);
    std::memcpy(sc_.token_ids.contents(), fold_toks, size_t(fold_T) * sizeof(int32_t));
    std::memcpy(sc_.H.contents(), fold_H, size_t(fold_T) * HC_D * sizeof(float));

    rt_.begin_batch();
    // Step 0: fold newly committed (fold_H, fold_toks) -> argmax_ids[0]
    encode_mtp_step(sc_.token_ids.slice(), sc_.H.slice(), static_cast<uint32_t>(fold_T),
                    st, /*compute_logits=*/true, sc_.argmax_ids.slice(0, sizeof(int32_t)));
    int committed_mtp_offset = st.mtp_qsa.seq_len;

    // Steps 1..depth-1: chain directly on GPU inside the SAME command buffer!
    GpuSlice h_row = sc_.H.slice(size_t(fold_T - 1) * HC_D * sizeof(float), HC_D * sizeof(float));
    for (int j = 1; j < depth; ++j) {
        rt_.barrier();
        GpuSlice prev_tok = sc_.argmax_ids.slice(size_t(j - 1) * sizeof(int32_t), sizeof(int32_t));
        GpuSlice next_tok = sc_.argmax_ids.slice(size_t(j) * sizeof(int32_t), sizeof(int32_t));
        encode_mtp_step(prev_tok, h_row, 1u, st, /*compute_logits=*/true, next_tok);
    }
    rt_.end_batch_and_wait();

    rollback_mtp_cache(st, committed_mtp_offset);
    const auto* ids = static_cast<const int32_t*>(sc_.argmax_ids.contents());
    return std::vector<int32_t>(ids, ids + depth);
}

// ============================================================================
// Exact Speculative Rollback (GDN + PLE + QSA + MTP)
// ============================================================================

void Qwen4Model::rollback_speculative(SequenceState& st, int verify_T, int accepted) const {
    if (accepted < 0 || accepted >= verify_T) {
        throw std::runtime_error("Invalid speculative rollback accepted count");
    }
    int retained = accepted + 1;
    int dropped = verify_T - retained;
    st.num_tokens -= dropped;
    if (dropped == 0) return;

    // 1. QSA layers: O(1) offset rollback!
    for (auto& qs : st.qsa) {
        qs.seq_len = qs.saved_seq_len + retained;
        qs.pooled_blocks = std::min(qs.pooled_blocks, qs.seq_len / cfg_.indexer_compress_ratio);
    }

    // 2. GDN layers: restore conv_state from saved_conv_prefix and replay exact FP32 ssm_state on GPU
    //    from single pre_ssm_state for `retained` steps (saves 420 MB RAM & 120 MB/verify DRAM writes!).
    size_t gdn_conv_rows = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1);
    size_t gdn_conv_dim = static_cast<size_t>(cfg_.gdn_conv_dim());

    for (auto& gs : st.gdn) {
        std::memcpy(gs.conv_state.contents(),
                    gs.saved_conv_prefix.data() + static_cast<size_t>(retained) * gdn_conv_dim,
                    gdn_conv_rows * gdn_conv_dim * sizeof(float));
    }

    if (!st.gdn.empty()) {
        uint32_t Hk = static_cast<uint32_t>(cfg_.linear_num_key_heads);
        uint32_t Hv = static_cast<uint32_t>(cfg_.linear_num_value_heads);
        uint32_t Dk = static_cast<uint32_t>(cfg_.linear_key_head_dim);
        uint32_t Dv = static_cast<uint32_t>(cfg_.linear_value_head_dim);
        GdnRecurParams rp{static_cast<uint32_t>(retained), Hk, Hv, Dk, Dv, 2u, gdn_bf16_ ? 1u : 0u};
        uint32_t tg_y = std::min(4u, Dv);
        rt_.begin_batch();
        for (auto& gs : st.gdn) {
            GpuSlice b[8] = {gs.verify_q.slice(), gs.verify_k.slice(), gs.verify_v.slice(),
                             gs.verify_g.slice(), gs.verify_beta.slice(),
                             gs.ssm_state.slice(), gs.verify_v.slice(), gs.pre_ssm_state.slice()};
            rt_.dispatch_threads("gdn_recurrence", Dim3{32u, Dv, Hv}, Dim3{32u, tg_y, 1u},
                                 b, 8, &rp, sizeof(rp), 8);
        }
        rt_.end_batch_and_wait();
    }

    // 3. PLE layers: exact match to oMLX LanguageModel._restore_ple_state.
    size_t ple_state_len = static_cast<size_t>((cfg_.ple_conv_kernel_size - 1) * cfg_.ngram_size);
    size_t HC_D = static_cast<size_t>(cfg_.hc_count * cfg_.hidden_size);
    size_t ctx_len = static_cast<size_t>(cfg_.ngram_size - 1);

    for (auto& ps : st.ple) {
        std::vector<int64_t> full_hist = ps.saved_history;
        for (int32_t id : ps.saved_input_ids) full_hist.push_back(static_cast<int64_t>(id));
        ps.history.assign(full_hist.begin() + retained, full_hist.begin() + retained + static_cast<ptrdiff_t>(ctx_len));

        if (ple_state_len > 0) {
            std::vector<float> full_conv;
            full_conv.reserve((ple_state_len + static_cast<size_t>(verify_T)) * HC_D);
            full_conv.insert(full_conv.end(), ps.saved_conv_state.begin(), ps.saved_conv_state.end());
            full_conv.insert(full_conv.end(), ps.saved_conv_inputs.begin(), ps.saved_conv_inputs.end());
            std::memcpy(ps.conv_state.contents(),
                        full_conv.data() + static_cast<size_t>(retained) * HC_D,
                        ple_state_len * HC_D * sizeof(float));
        }
    }
}

void Qwen4Model::rollback_mtp_cache(SequenceState& st, int target_offset) const {
    st.mtp_qsa.seq_len = target_offset;
    st.mtp_qsa.pooled_blocks = std::min(st.mtp_qsa.pooled_blocks,
                                        target_offset / cfg_.indexer_compress_ratio);
}

// ============================================================================
// Hybrid State Export/Import for Tiered SSD Prefix Cache
// ============================================================================

HybridStateBlob Qwen4Model::export_state(const SequenceState& st, const std::vector<int32_t>& tokens) const {
    HybridStateBlob blob;
    blob.config_hash = config_hash_;
    blob.tokens = tokens;

    blob.gdn_layers.resize(st.gdn.size());
    for (size_t i = 0; i < st.gdn.size(); ++i) {
        size_t nc = st.gdn[i].conv_state.nbytes() / sizeof(float);
        blob.gdn_layers[i].conv_state.resize(nc);
        std::memcpy(blob.gdn_layers[i].conv_state.data(), st.gdn[i].conv_state.contents(), nc * sizeof(float));
        if (gdn_bf16_) {
            size_t ns = st.gdn[i].ssm_state.nbytes() / sizeof(uint16_t);
            blob.gdn_layers[i].ssm_bf16.resize(ns);
            std::memcpy(blob.gdn_layers[i].ssm_bf16.data(), st.gdn[i].ssm_state.contents(), ns * sizeof(uint16_t));
        } else {
            size_t ns = st.gdn[i].ssm_state.nbytes() / sizeof(float);
            blob.gdn_layers[i].ssm_state.resize(ns);
            std::memcpy(blob.gdn_layers[i].ssm_state.data(), st.gdn[i].ssm_state.contents(), ns * sizeof(float));
        }
    }

    blob.ple_layers.resize(st.ple.size());
    for (size_t i = 0; i < st.ple.size(); ++i) {
        blob.ple_layers[i].layer_idx = st.ple[i].layer_idx;
        blob.ple_layers[i].history = st.ple[i].history;
        size_t nc = st.ple[i].conv_state.nbytes() / sizeof(float);
        blob.ple_layers[i].conv_state.resize(nc);
        std::memcpy(blob.ple_layers[i].conv_state.data(), st.ple[i].conv_state.contents(), nc * sizeof(float));
    }

    size_t Hkv = static_cast<size_t>(cfg_.num_key_value_heads);
    size_t D = static_cast<size_t>(cfg_.head_dim);
    size_t idx_D = static_cast<size_t>(cfg_.indexer_head_dim);
    blob.qsa_layers.resize(st.qsa.size());
    for (size_t i = 0; i < st.qsa.size(); ++i) {
        const auto& qs = st.qsa[i];
        auto& qb = blob.qsa_layers[i];
        qb.seq_len = qs.seq_len;
        size_t L = static_cast<size_t>(qs.seq_len);
        qb.is_q8 = (kv_dtype_ == KvCacheDType::Q8);
        qb.ik_raw_bf16.resize(L * idx_D);
        qb.ipos.resize(L);

        if (qb.is_q8) {
            qb.k_q8.resize(Hkv * L * D);
            qb.v_q8.resize(Hkv * L * D);
            qb.k_scales.resize(Hkv * L);
            qb.v_scales.resize(Hkv * L);
            for (size_t h = 0; h < Hkv; ++h) {
                size_t src_row = h * static_cast<size_t>(qs.max_seq) * D;
                size_t dst_row = h * L * D;
                std::memcpy(qb.k_q8.data() + dst_row,
                            static_cast<const int8_t*>(qs.k_cache.contents()) + src_row, L * D);
                std::memcpy(qb.v_q8.data() + dst_row,
                            static_cast<const int8_t*>(qs.v_cache.contents()) + src_row, L * D);
                std::memcpy(qb.k_scales.data() + h * L,
                            static_cast<const float*>(qs.k_scales.contents()) + h * static_cast<size_t>(qs.max_seq),
                            L * sizeof(float));
                std::memcpy(qb.v_scales.data() + h * L,
                            static_cast<const float*>(qs.v_scales.contents()) + h * static_cast<size_t>(qs.max_seq),
                            L * sizeof(float));
            }
        } else {
            qb.k_bf16.resize(Hkv * L * D);
            qb.v_bf16.resize(Hkv * L * D);
            for (size_t h = 0; h < Hkv; ++h) {
                size_t src_row = h * static_cast<size_t>(qs.max_seq) * D;
                size_t dst_row = h * L * D;
                if (kv_dtype_ == KvCacheDType::BF16) {
                    std::memcpy(qb.k_bf16.data() + dst_row,
                                static_cast<const uint16_t*>(qs.k_cache.contents()) + src_row, L * D * 2);
                    std::memcpy(qb.v_bf16.data() + dst_row,
                                static_cast<const uint16_t*>(qs.v_cache.contents()) + src_row, L * D * 2);
                } else {
                    const float* kf = static_cast<const float*>(qs.k_cache.contents()) + src_row;
                    const float* vf = static_cast<const float*>(qs.v_cache.contents()) + src_row;
                    for (size_t j = 0; j < L * D; ++j) {
                        qb.k_bf16[dst_row + j] = f32_to_bf16(kf[j]);
                        qb.v_bf16[dst_row + j] = f32_to_bf16(vf[j]);
                    }
                }
            }
        }
        if (kv_dtype_ != KvCacheDType::F32) {
            std::memcpy(qb.ik_raw_bf16.data(), qs.ik_raw_cache.contents(), L * idx_D * 2);
        } else {
            const float* ikf = static_cast<const float*>(qs.ik_raw_cache.contents());
            for (size_t j = 0; j < L * idx_D; ++j) qb.ik_raw_bf16[j] = f32_to_bf16(ikf[j]);
        }
        std::memcpy(qb.ipos.data(), qs.ipos_cache.contents(), L * sizeof(int32_t));
    }
    return blob;
}

void Qwen4Model::import_state(SequenceState& st, const HybridStateBlob& blob) const {
    bool full_overwrite = (blob.gdn_layers.size() >= st.gdn.size()) &&
                          (blob.ple_layers.size() >= st.ple.size());
    reset_state(st, /*zero_gdn=*/!full_overwrite);
    st.num_tokens = static_cast<int>(blob.tokens.size());

    for (size_t i = 0; i < st.gdn.size() && i < blob.gdn_layers.size(); ++i) {
        std::memcpy(st.gdn[i].conv_state.contents(), blob.gdn_layers[i].conv_state.data(),
                    blob.gdn_layers[i].conv_state.size() * sizeof(float));
        if (gdn_bf16_) {
            uint16_t* dst = static_cast<uint16_t*>(st.gdn[i].ssm_state.contents());
            if (!blob.gdn_layers[i].ssm_bf16.empty()) {
                std::memcpy(dst, blob.gdn_layers[i].ssm_bf16.data(),
                            blob.gdn_layers[i].ssm_bf16.size() * sizeof(uint16_t));
            } else {
                for (size_t j = 0; j < blob.gdn_layers[i].ssm_state.size(); ++j) {
                    dst[j] = f32_to_bf16(blob.gdn_layers[i].ssm_state[j]);
                }
            }
        } else {
            float* dst = static_cast<float*>(st.gdn[i].ssm_state.contents());
            if (!blob.gdn_layers[i].ssm_bf16.empty()) {
                for (size_t j = 0; j < blob.gdn_layers[i].ssm_bf16.size(); ++j) {
                    dst[j] = bf16_to_f32(blob.gdn_layers[i].ssm_bf16[j]);
                }
            } else {
                std::memcpy(dst, blob.gdn_layers[i].ssm_state.data(),
                            blob.gdn_layers[i].ssm_state.size() * sizeof(float));
            }
        }
    }
    for (size_t i = 0; i < st.ple.size() && i < blob.ple_layers.size(); ++i) {
        st.ple[i].history = blob.ple_layers[i].history;
        std::memcpy(st.ple[i].conv_state.contents(), blob.ple_layers[i].conv_state.data(),
                    blob.ple_layers[i].conv_state.size() * sizeof(float));
    }

    size_t Hkv = static_cast<size_t>(cfg_.num_key_value_heads);
    size_t D = static_cast<size_t>(cfg_.head_dim);
    size_t idx_D = static_cast<size_t>(cfg_.indexer_head_dim);
    for (size_t i = 0; i < st.qsa.size() && i < blob.qsa_layers.size(); ++i) {
        auto& qs = st.qsa[i];
        const auto& qb = blob.qsa_layers[i];
        size_t L = static_cast<size_t>(qb.seq_len);
        qs.seq_len = qb.seq_len;
        qs.pooled_blocks = 0; // lazily rebuilt on next QSA forward!
        for (size_t h = 0; h < Hkv; ++h) {
            size_t dst_row = h * static_cast<size_t>(qs.max_seq) * D;
            size_t src_row = h * L * D;
            if (kv_dtype_ == KvCacheDType::Q8 && qb.is_q8) {
                // Zero-overhead native Q8 -> Q8 memcpy!
                std::memcpy(static_cast<int8_t*>(qs.k_cache.contents()) + dst_row,
                            qb.k_q8.data() + src_row, L * D);
                std::memcpy(static_cast<int8_t*>(qs.v_cache.contents()) + dst_row,
                            qb.v_q8.data() + src_row, L * D);
                std::memcpy(static_cast<float*>(qs.k_scales.contents()) + h * static_cast<size_t>(qs.max_seq),
                            qb.k_scales.data() + h * L, L * sizeof(float));
                std::memcpy(static_cast<float*>(qs.v_scales.contents()) + h * static_cast<size_t>(qs.max_seq),
                            qb.v_scales.data() + h * L, L * sizeof(float));
            } else if (kv_dtype_ == KvCacheDType::Q8 && !qb.is_q8) {
                int8_t* k8 = static_cast<int8_t*>(qs.k_cache.contents()) + dst_row;
                int8_t* v8 = static_cast<int8_t*>(qs.v_cache.contents()) + dst_row;
                float* ks = static_cast<float*>(qs.k_scales.contents()) + h * static_cast<size_t>(qs.max_seq);
                float* vs = static_cast<float*>(qs.v_scales.contents()) + h * static_cast<size_t>(qs.max_seq);
                for (size_t t_i = 0; t_i < L; ++t_i) {
                    float kamax = 0.0f, vamax = 0.0f;
                    for (size_t d = 0; d < D; ++d) {
                        kamax = std::max(kamax, std::fabs(bf16_to_f32(qb.k_bf16[src_row + t_i * D + d])));
                        vamax = std::max(vamax, std::fabs(bf16_to_f32(qb.v_bf16[src_row + t_i * D + d])));
                    }
                    float ksc = std::max(kamax / 127.0f, 1e-8f);
                    float vsc = std::max(vamax / 127.0f, 1e-8f);
                    ks[t_i] = ksc;
                    vs[t_i] = vsc;
                    float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
                    for (size_t d = 0; d < D; ++d) {
                        float kv = std::clamp(std::nearbyint(bf16_to_f32(qb.k_bf16[src_row + t_i * D + d]) * kinv), -127.0f, 127.0f);
                        float vv = std::clamp(std::nearbyint(bf16_to_f32(qb.v_bf16[src_row + t_i * D + d]) * vinv), -127.0f, 127.0f);
                        k8[t_i * D + d] = static_cast<int8_t>(kv);
                        v8[t_i * D + d] = static_cast<int8_t>(vv);
                    }
                }
            } else if (kv_dtype_ == KvCacheDType::BF16) {
                uint16_t* kb = static_cast<uint16_t*>(qs.k_cache.contents()) + dst_row;
                uint16_t* vb = static_cast<uint16_t*>(qs.v_cache.contents()) + dst_row;
                if (qb.is_q8) {
                    const float* ks = qb.k_scales.data() + h * L;
                    const float* vs = qb.v_scales.data() + h * L;
                    for (size_t t_i = 0; t_i < L; ++t_i) {
                        float ksc = ks[t_i], vsc = vs[t_i];
                        for (size_t d = 0; d < D; ++d) {
                            kb[t_i * D + d] = f32_to_bf16(static_cast<float>(qb.k_q8[src_row + t_i * D + d]) * ksc);
                            vb[t_i * D + d] = f32_to_bf16(static_cast<float>(qb.v_q8[src_row + t_i * D + d]) * vsc);
                        }
                    }
                } else {
                    std::memcpy(kb, qb.k_bf16.data() + src_row, L * D * 2);
                    std::memcpy(vb, qb.v_bf16.data() + src_row, L * D * 2);
                }
            } else {
                float* kf = static_cast<float*>(qs.k_cache.contents()) + dst_row;
                float* vf = static_cast<float*>(qs.v_cache.contents()) + dst_row;
                if (qb.is_q8) {
                    const float* ks = qb.k_scales.data() + h * L;
                    const float* vs = qb.v_scales.data() + h * L;
                    for (size_t t_i = 0; t_i < L; ++t_i) {
                        float ksc = ks[t_i], vsc = vs[t_i];
                        for (size_t d = 0; d < D; ++d) {
                            kf[t_i * D + d] = static_cast<float>(qb.k_q8[src_row + t_i * D + d]) * ksc;
                            vf[t_i * D + d] = static_cast<float>(qb.v_q8[src_row + t_i * D + d]) * vsc;
                        }
                    }
                } else {
                    for (size_t j = 0; j < L * D; ++j) {
                        kf[j] = bf16_to_f32(qb.k_bf16[src_row + j]);
                        vf[j] = bf16_to_f32(qb.v_bf16[src_row + j]);
                    }
                }
            }
        }
        if (kv_dtype_ != KvCacheDType::F32) {
            std::memcpy(qs.ik_raw_cache.contents(), qb.ik_raw_bf16.data(), L * idx_D * 2);
        } else {
            float* ikf = static_cast<float*>(qs.ik_raw_cache.contents());
            for (size_t j = 0; j < L * idx_D; ++j) ikf[j] = bf16_to_f32(qb.ik_raw_bf16[j]);
        }
        std::memcpy(qs.ipos_cache.contents(), qb.ipos.data(), L * sizeof(int32_t));
    }
}

const float* Qwen4Model::last_hidden_H() const {
    return static_cast<const float*>(sc_.H.contents());
}

PleStats Qwen4Model::ple_stats() const {
    PleStats total{};
    for (const auto& L : layers_) {
        if (L.has_ple && L.ple.table) {
            auto s = L.ple.table->stats();
            total.lookups += s.lookups;
            total.cache_hits += s.cache_hits;
            total.ssd_reads += s.ssd_reads;
            total.ssd_bytes += s.ssd_bytes;
        }
    }
    return total;
}

MoeSsdStats Qwen4Model::moe_ssd_stats() const {
    return moe_streamer_ ? moe_streamer_->stats() : MoeSsdStats{};
}

} // namespace q4
