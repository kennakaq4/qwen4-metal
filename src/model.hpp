#pragma once

#include "config.hpp"
#include "metal_runtime.hpp"
#include "ple_ssd.hpp"
#include "prefix_cache.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// Descriptor for a linear or MoE projection weight (quantized MLX affine or dense F32/F16/BF16).
struct LinearWeight {
    GpuSlice weight;
    GpuSlice scales;
    GpuSlice biases;
    uint32_t out_features = 0;
    uint32_t in_features = 0;
    uint32_t num_experts = 0; // 0 for standard linear, E for SwitchGLU MoE
    uint32_t bits = 0;        // 0 = dense
    uint32_t group_size = 64;
    uint32_t weight_dt = 0;   // 0=F32, 1=F16, 2=BF16
    uint32_t scale_dt = 0;
    uint32_t packed_cols = 0;
    uint32_t row_offset = 0;  // non-zero when block_inject_weight is sliced from stacked input_mix_weight_down
};

struct HyperConnWeights {
    GpuBuffer hc_norm_gamma; // FP32 [hc_count * D] (already 1+w or w)
    LinearWeight down;
    LinearWeight up;
    LinearWeight inject; // empty for final hyper_connection_mixer
    bool has_inject = true;
};

struct MoeWeights {
    LinearWeight router_gate;
    LinearWeight switch_gate;
    LinearWeight switch_up;
    LinearWeight switch_down;
    LinearWeight shared_gate;
    LinearWeight shared_up;
    LinearWeight shared_down;
    LinearWeight shared_expert_gate;

    // Optional SSD-offloaded active-expert streaming metadata (for 16GB Macs):
    bool ssd_offload = false;
    int ssd_pool_id = -1;
    SsdMoeProjMeta ssd_gate;
    SsdMoeProjMeta ssd_up;
    SsdMoeProjMeta ssd_down;
};

struct GdnWeights {
    LinearWeight in_proj_qkv;
    LinearWeight in_proj_z;
    LinearWeight in_proj_b;
    LinearWeight in_proj_a;
    LinearWeight in_proj_zba; // Load-time concatenated [z; b; a] (eliminates 60 dispatches/step!)
    bool has_fused_zba = false;
    LinearWeight out_proj;
    GpuBuffer conv1d_w; // FP32 [conv_dim, conv_kernel]
    GpuBuffer A_log;    // FP32 [Hv]
    GpuBuffer dt_bias;  // FP32 [Hv]
    GpuBuffer norm_w;   // FP32 [Dv] (1-centered!)
};

struct QsaWeights {
    LinearWeight q_proj;
    LinearWeight k_proj;
    LinearWeight v_proj;
    LinearWeight o_proj;
    GpuBuffer q_norm_gamma; // FP32 [head_dim]
    GpuBuffer k_norm_gamma; // FP32 [head_dim]

    LinearWeight idx_qk_proj;
    GpuBuffer idx_q_norm_gamma; // FP32 [indexer_head_dim]
    GpuBuffer idx_k_norm_gamma; // FP32 [indexer_head_dim]
};

struct PleWeights {
    int ple_index = -1;
    std::unique_ptr<PleSsdTable> table;
    LinearWeight key_proj;
    LinearWeight value_proj;
    GpuBuffer norm_key_gamma;
    GpuBuffer norm_query_gamma;
    GpuBuffer norm_conv_gamma;
    GpuBuffer conv1d_w; // FP32 [hc_count * D, ple_conv_kernel_size]
};

struct DecoderLayerWeights {
    bool is_linear = true;
    HyperConnWeights attn_hc;
    HyperConnWeights mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    MoeWeights moe;
    bool has_ple = false;
    PleWeights ple;
};

struct MtpWeights {
    bool loaded = false;
    GpuBuffer pre_fc_norm_embed_gamma;  // FP32 [D]
    GpuBuffer pre_fc_norm_hidden_gamma; // FP32 [hc_count * D]
    LinearWeight fc_embedding;
    LinearWeight fc_hidden;
    DecoderLayerWeights layer; // 1 QSA + MoE layer
    HyperConnWeights mixer;    // final mixer (has_inject = false)
};

// Runtime recurrent / KV / indexer / PLE state for a single active sequence,
// with built-in GPU snapshot buffers for zero-overhead Lightning MTP rollback!
struct GdnLayerState {
    GpuBuffer conv_state;      // FP32 [conv_kernel - 1, conv_dim]
    GpuBuffer conv_state_alt;  // ping-pong buffer (eliminates 30 copy_f32 dispatches/step)
    GpuBuffer ssm_state;       // FP32 [Hv, Dv, Dk]
    // Lean rollback buffers captured during MTP verify pass of K tokens (pre-allocated once!):
    // Stores ONLY 1 pre-verify ssm_state (60 MB total vs 480 MB for K snapshots -> saves 420 MB RAM!)
    // plus tiny verify_q/k/v/g/beta (~7.7 MB total) for exact GPU replay when dropped > 0.
    std::vector<float> saved_conv_prefix; // [conv_kernel - 1 + max_verify, conv_dim]
    GpuBuffer verify_qkv_buf;             // FP32 [max_verify, conv_dim]
    GpuBuffer pre_ssm_state;              // FP32 [Hv, Dv, Dk]
    GpuBuffer verify_q;                   // FP32 [max_verify, Hk * Dk]
    GpuBuffer verify_k;                   // FP32 [max_verify, Hk * Dk]
    GpuBuffer verify_v;                   // FP32 [max_verify, Hv * Dv]
    GpuBuffer verify_g;                   // FP32 [max_verify, Hv]
    GpuBuffer verify_beta;                // FP32 [max_verify, Hv]
};

struct PleLayerState {
    int layer_idx = -1;
    std::vector<int64_t> history; // [ngram_size - 1]
    GpuBuffer conv_state;         // FP32 [short_conv_state_len, hc_count * D]
    GpuBuffer conv_state_alt;     // ping-pong buffer (eliminates copy_f32 dispatch)
    // Rollback snapshots captured during MTP verify (pre-allocated once!):
    std::vector<int64_t> saved_history;
    std::vector<int32_t> saved_input_ids;
    std::vector<float> saved_conv_state;
    std::vector<float> saved_conv_inputs;
    GpuBuffer verify_norm_buf;            // FP32 [max_verify, hc_count * D]
};

enum class KvCacheDType : uint32_t {
    F32 = 0,
    BF16 = 1,
    Q8 = 2,
};

struct QsaLayerState {
    int seq_len = 0;
    int max_seq = 0;
    int pooled_blocks = 0;
    GpuBuffer k_cache;         // [Hkv, max_seq, head_dim] (f32, bf16, or int8 for Q8)
    GpuBuffer v_cache;         // [Hkv, max_seq, head_dim] (f32, bf16, or int8 for Q8)
    GpuBuffer k_scales;        // [Hkv, max_seq] FP32 symmetric scale (for Q8; 4B dummy otherwise)
    GpuBuffer v_scales;        // [Hkv, max_seq] FP32 symmetric scale (for Q8; 4B dummy otherwise)
    GpuBuffer ik_raw_cache;    // [max_seq, indexer_head_dim] (bf16 or f32)
    GpuBuffer ipos_cache;      // [max_seq] int32
    GpuBuffer ik_pooled_cache; // [max_blocks, indexer_head_dim] FP32
    // Pre-verify length for instant O(1) rollback:
    int saved_seq_len = 0;
};

struct SequenceState {
    int num_tokens = 0;
    int max_seq = 0;
    int max_verify_steps = 8;
    KvCacheDType kv_dtype = KvCacheDType::BF16;
    bool gdn_bf16 = false;
    std::vector<GdnLayerState> gdn;
    std::vector<PleLayerState> ple;
    std::vector<QsaLayerState> qsa;
    QsaLayerState mtp_qsa;
    int mtp_hist_offset = 0;
};

struct ModelLoadOptions {
    bool ple_ssd_offload = true;
    size_t ple_cache_mb = 256;
    bool load_mtp = true;
    KvCacheDType kv_dtype = KvCacheDType::BF16;
    bool gdn_bf16 = false; // Store GDN ssm_state in BF16 (accumulates in FP32; halves GDN DRAM & cache size)
    int max_seq_len = 16384;
    int max_chunk_tokens = 128; // scratch buffer capacity per forward chunk
    // 16GB Low-Memory / Hybrid SSD-MoE execution options:
    int moe_ssd_layers = -1;    // -1: auto from ram_budget_gb; 0: all MoE in RAM; >0: offload last N backbone MoE layers to SSD
    size_t moe_cache_mb = 512;  // Raw-byte LRU cache in RAM for SSD-offloaded MoE experts
    double ram_budget_gb = 0.0; // 0.0: auto (8.5 GiB on <=16GB Macs, unlimited on >=24GB Macs)
    int cmd_layers = 0;         // 0: auto (8 layers/cmdbuf when resident_bytes > 0.72 * recommended_working_set)
};

struct ForwardResult {
    // Points into model scratch buffers (valid until next forward call):
    const float* logits = nullptr;        // [logits_rows, vocab_size]
    const float* pre_mixer_H = nullptr;   // [T, hc_count * D] (captured for Lightning MTP)
    int logits_rows = 0;
    int32_t argmax_token = -1;            // GPU argmax of last row when requested
    std::vector<int32_t> argmax_tokens;   // GPU argmax for all T rows (MTP verify)
};

class Qwen4Model {
public:
    Qwen4Model(MetalRuntime& rt);

    void load(const std::string& model_dir, const ModelLoadOptions& opts = {});
    // Build synthetic random-weight model in memory for standalone GPU bandwidth/throughput benchmarking.
    void load_synthetic_benchmark(const Qwen4Config& cfg, int max_seq_len = 2048,
                                  KvCacheDType kv_dtype = KvCacheDType::BF16,
                                  bool gdn_bf16 = false);

    const Qwen4Config& config() const { return cfg_; }
    uint64_t config_hash() const { return config_hash_; }
    bool has_mtp() const { return mtp_.loaded; }
    KvCacheDType kv_dtype() const { return kv_dtype_; }
    bool gdn_bf16() const { return gdn_bf16_; }
    int max_seq_default() const { return max_seq_default_; }
    size_t resident_weight_bytes() const { return resident_bytes_; }
    int moe_ssd_layers_count() const { return num_moe_ssd_layers_; }
    int cmd_layers() const { return effective_cmd_layers_; }
    MoeSsdStats moe_ssd_stats() const;

    SequenceState create_state(int max_seq_len = 0) const;
    void reset_state(SequenceState& st, bool zero_gdn = true) const;

    // Backbone forward pass on tokens[0..T-1].
    // - compute_all_logits: if false, runs lm_head ONLY on the last token (massive prefill speedup!).
    // - capture_verify_snapshots: saves GDN/PLE/QSA snapshots for Lightning MTP rollback!
    // - stop_after_layers: >0 stops after N layers (used by contract fixture test!).
    ForwardResult forward(const int32_t* tokens,
                          int T,
                          SequenceState& st,
                          bool compute_all_logits = false,
                          bool capture_verify_snapshots = false,
                          bool compute_gpu_argmax = false,
                          int stop_after_layers = -1,
                          bool compute_logits = true);

    // Lightning MTP 1-layer draft step: fuses pre-mixer hidden [T, hc_count*D] with embed(next_tokens),
    // runs mtp.layers.0 + mtp.hyper_connection_mixer, and optionally lm_head on the last row.
    // Writes resulting pre-mixer H_mtp [T, hc_count*D] into out_h_mtp (if non-null).
    ForwardResult mtp_forward(const float* hidden_H,
                              const int32_t* next_tokens,
                              int T,
                              SequenceState& st,
                              bool compute_logits,
                              bool compute_gpu_argmax,
                              std::vector<float>* out_h_mtp = nullptr);

    // Single-command-buffer greedy MTP drafting: folds (fold_H, fold_toks) and chains all `depth`
    // draft tokens entirely on GPU with zero intermediate CPU-GPU syncs, then rolls back mtp_qsa.
    std::vector<int32_t> mtp_draft_greedy(const float* fold_H,
                                          const int32_t* fold_toks,
                                          int fold_T,
                                          int depth,
                                          SequenceState& st);

    // Roll back speculative verify window of length `verify_T` keeping `accepted + 1` tokens
    // (`accepted` in [0, verify_T - 1]).
    void rollback_speculative(SequenceState& st, int verify_T, int accepted) const;

    // Roll back MTP QSA cache to exact offset `target_offset` (after chained drafting).
    void rollback_mtp_cache(SequenceState& st, int target_offset) const;

    // Serialize/restore hybrid state for SSD Prefix Cache (oMLX-style instant prompt reuse).
    HybridStateBlob export_state(const SequenceState& st, const std::vector<int32_t>& tokens) const;
    void import_state(SequenceState& st, const HybridStateBlob& blob) const;

    // Access final hidden buffer H [T, hc_count*D] (used by contract test verification).
    const float* last_hidden_H() const;
    PleStats ple_stats() const;

private:
    MetalRuntime& rt_;
    Qwen4Config cfg_;
    uint64_t config_hash_ = 0;
    SafetensorsStore store_;
    std::vector<GpuBuffer> mapped_file_bufs_;
    std::vector<GpuBuffer> owned_weight_bufs_; // for converted FP32 norms / conv weights / synthetic weights

    LinearWeight embed_tokens_;
    LinearWeight lm_head_;
    std::vector<DecoderLayerWeights> layers_;
    HyperConnWeights final_mixer_;
    MtpWeights mtp_;

    bool ones_centered_norm_ = false;
    KvCacheDType kv_dtype_ = KvCacheDType::BF16;
    bool gdn_bf16_ = false;
    int max_seq_default_ = 16384;
    int max_chunk_tokens_ = 128;
    size_t resident_bytes_ = 0;
    std::unique_ptr<MoeExpertStreamer> moe_streamer_;
    int num_moe_ssd_layers_ = 0;
    int effective_cmd_layers_ = 0;
    uint32_t max_ssd_experts_ = 0;

    struct GpuExpertPool {
        size_t gw_b = 0, gs_b = 0, gb_b = 0;
        size_t uw_b = 0, us_b = 0, ub_b = 0;
        size_t dw_b = 0, ds_b = 0, db_b = 0;
        size_t num_slots = 0;
        int streamer_pool_id = -1;
        GpuBuffer gate_w, gate_s, gate_b;
        GpuBuffer up_w, up_s, up_b;
        GpuBuffer down_w, down_s, down_b;
    };
    std::vector<GpuExpertPool> ssd_gpu_pools_;

    // Reusable GPU scratch workspace (zero per-step allocations!)
    struct Scratch {
        int cap_T = 0;
        int cap_blocks = 0;
        GpuBuffer token_ids;       // int32 [cap_T]
        GpuBuffer H;               // float [cap_T, hc_count * D] (also serves as pre-mixer H)
        GpuBuffer hc_normed;       // float [cap_T, hc_count * D]
        GpuBuffer hc_down;         // float [cap_T, hc_lowrank]
        GpuBuffer hc_up;           // float [cap_T, hc_count * D]
        GpuBuffer hc_inj;          // float [cap_T, hc_count]
        GpuBuffer mixed;           // float [cap_T, D]
        GpuBuffer branch;          // float [cap_T, D]

        // PLE scratch
        GpuBuffer ple_embeds;      // float [cap_T, ple_embed_dim]
        GpuBuffer ple_k_raw;       // float [cap_T, hc_count * D]
        GpuBuffer ple_k;           // float [cap_T, hc_count * D]
        GpuBuffer ple_q;           // float [cap_T, hc_count * D]
        GpuBuffer ple_v;           // float [cap_T, D]
        GpuBuffer ple_gated;       // float [cap_T, hc_count * D]
        GpuBuffer ple_normed;      // float [cap_T, hc_count * D]
        GpuBuffer ple_conv_out;    // float [cap_T, hc_count * D]

        // GDN scratch
        GpuBuffer gdn_qkv;         // float [cap_T, conv_dim]
        GpuBuffer gdn_zba;         // float [cap_T, Hv * Dv + 2 * Hv] (fused z | b | a)
        GpuBuffer gdn_z;           // float [cap_T, Hv * Dv]
        GpuBuffer gdn_a;           // float [cap_T, Hv]
        GpuBuffer gdn_b;           // float [cap_T, Hv]
        GpuBuffer gdn_q;           // float [cap_T, Hk * Dk]
        GpuBuffer gdn_k;           // float [cap_T, Hk * Dk]
        GpuBuffer gdn_v;           // float [cap_T, Hv * Dv]
        GpuBuffer gdn_g;           // float [cap_T, Hv]
        GpuBuffer gdn_beta;        // float [cap_T, Hv]
        GpuBuffer gdn_y;           // float [cap_T, Hv * Dv]
        GpuBuffer gdn_normed;      // float [cap_T, Hv * Dv]
        // Chunked parallel GDN (WY + FP32 MMA, T >= 16) scratch
        GpuBuffer gdn_chunk_W;     // float [Hv, ceil(cap_T/16)*16, Dk]
        GpuBuffer gdn_chunk_U;     // float [Hv, ceil(cap_T/16)*16, Dv]
        GpuBuffer gdn_chunk_Qs;    // float [Hv, ceil(cap_T/16)*16, Dk]
        GpuBuffer gdn_chunk_Ke;    // float [Hv, ceil(cap_T/16)*16, Dk]
        GpuBuffer gdn_chunk_M;     // float [Hv, ceil(cap_T/16), 16, 16]
        GpuBuffer gdn_chunk_decay; // float [Hv, ceil(cap_T/16)]

        // QSA scratch
        GpuBuffer qsa_qg;          // float [cap_T, Hq * 2 * head_dim]
        GpuBuffer qsa_q;           // float [cap_T, Hq * head_dim]
        GpuBuffer qsa_gate;        // float [cap_T, Hq * head_dim]
        GpuBuffer qsa_k;           // float [cap_T, Hkv * head_dim]
        GpuBuffer qsa_v;           // float [cap_T, Hkv * head_dim]
        GpuBuffer qsa_iqk;         // float [cap_T, (idx_H + 1) * idx_D]
        GpuBuffer qsa_iq;          // float [cap_T, idx_H * idx_D]
        GpuBuffer qsa_idx_scores;  // float [cap_T, cap_blocks]
        GpuBuffer qsa_sel_blocks;  // uint32 [cap_T, block_topk]
        GpuBuffer qsa_attn_out;    // float [cap_T, Hq * head_dim]
        GpuBuffer qsa_split_out;   // float [cap_T, Hq, 8, head_dim] (FlashDecoding Split-KV)
        GpuBuffer qsa_split_ms;    // float2 [cap_T, Hq, 8] (partial max, sum_exp)

        // MoE scratch
        GpuBuffer moe_logits;        // float [cap_T, num_experts]
        GpuBuffer moe_ids;           // int32 [cap_T, top_k]
        GpuBuffer moe_weights;       // float [cap_T, top_k]
        GpuBuffer moe_sorted_tk;     // uint32 [cap_T * top_k]
        GpuBuffer moe_single_tk;     // uint32 [cap_T * top_k] (tb==1 fast-path slots)
        GpuBuffer moe_tile_expert;     // uint32 [cap_T * top_k]
        GpuBuffer moe_tile_offset;     // uint32 [cap_T * top_k]
        GpuBuffer moe_tile_count;      // uint32 [cap_T * top_k]
        GpuBuffer moe_mma_tile_expert; // uint32 [cap_T * top_k] (tb >= 5 MMA tiles for T >= 9)
        GpuBuffer moe_mma_tile_offset; // uint32 [cap_T * top_k]
        GpuBuffer moe_mma_tile_count;  // uint32 [cap_T * top_k]
        GpuBuffer moe_indirect_args;   // uint32 [36] (9 x 16B padded indirect args: 3 single + 3 multi + 3 mma)
        GpuBuffer moe_gate;          // float [cap_T, top_k, moe_inter]
        GpuBuffer moe_up;          // float [cap_T, top_k, moe_inter]
        GpuBuffer moe_act;         // float [cap_T, top_k, moe_inter]
        GpuBuffer moe_down;        // float [cap_T, top_k, D]
        GpuBuffer shared_gate;     // float [cap_T, shared_inter]
        GpuBuffer shared_up;       // float [cap_T, shared_inter]
        GpuBuffer shared_act;      // float [cap_T, shared_inter]
        GpuBuffer shared_out;      // float [cap_T, D]
        GpuBuffer shared_scale;    // float [cap_T]
        // SSD-MoE zero-copy active-expert slot index map (allocated only when num_moe_ssd_layers_ > 0)
        GpuBuffer moe_local_ids;   // int32 [cap_T, top_k] -> persistent GpuExpertPool slot_id

        // MTP & Logits scratch
        GpuBuffer mtp_embed;       // float [cap_T, D]
        GpuBuffer mtp_embed_norm;  // float [cap_T, D]
        GpuBuffer mtp_proj_embed;  // float [cap_T, D]
        GpuBuffer mtp_hid_norm;    // float [cap_T, hc_count * D]
        GpuBuffer mtp_proj_hid;    // float [cap_T, hc_count * D]
        GpuBuffer logits;          // float [cap_T, vocab_size]
        GpuBuffer argmax_part_vals;// float [cap_T, 64]
        GpuBuffer argmax_part_idxs;// uint32 [cap_T, 64]
        GpuBuffer argmax_ids;      // int32 [cap_T]
    } sc_;

    void ensure_scratch(int T, int max_blocks);

    GpuSlice slice_for_tensor(const TensorMeta& meta);
    GpuBuffer load_norm_gamma(const std::string& key, bool zero_centered);
    GpuBuffer load_conv1d_weight(const std::string& key);
    GpuBuffer load_f32_vec(const std::string& key);
    LinearWeight load_linear(const std::string& prefix, uint32_t expected_out = 0, uint32_t row_offset = 0);
    LinearWeight load_moe_linear(const std::string& prefix);
    LinearWeight inspect_moe_linear_meta(const std::string& prefix, SsdMoeProjMeta& ssd_meta, size_t& out_bytes) const;
    void load_moe_non_switch(const std::string& prefix, MoeWeights& m);
    void bind_moe_switch_ssd(const std::string& prefix, MoeWeights& m);
    HyperConnWeights load_hc(const std::string& prefix, bool has_inject);
    MoeWeights load_moe(const std::string& prefix, int num_experts);
    QsaWeights load_qsa(const std::string& prefix);
    GdnWeights load_gdn(const std::string& prefix);
    void try_fuse_gdn_zba(GdnWeights& g, const std::string* z_prefix = nullptr,
                          const std::string* b_prefix = nullptr, const std::string* a_prefix = nullptr);
    void load_ple(int layer_idx, int ple_idx, PleWeights& out, const ModelLoadOptions& opts);

    // GPU encoding helpers (called inside an active MetalRuntime batch)
    void encode_linear(const LinearWeight& w, GpuSlice x, GpuSlice y, uint32_t T);
    void encode_rmsnorm(GpuSlice x, GpuSlice gamma, GpuSlice y, uint32_t rows, uint32_t dim, uint32_t weight_mod);
    void encode_hc_mix(const HyperConnWeights& hc, GpuSlice H, GpuSlice mixed_out, GpuSlice inj_out,
                       uint32_t T, bool skip_norm = false);
    void encode_hc_write(GpuSlice H, GpuSlice branch, GpuSlice inj, uint32_t T);
    void encode_hc_write_and_norm(GpuSlice H, GpuSlice branch, GpuSlice inj, GpuSlice next_gamma, uint32_t T);
    void encode_argmax_rows(GpuSlice logits, GpuSlice out_ids, uint32_t V, uint32_t T_rows);
    void encode_gdn(const GdnWeights& w, GdnLayerState& st, GpuSlice x, GpuSlice out,
                    uint32_t T, bool capture_verify);
    void encode_qsa(const QsaWeights& w, QsaLayerState& st, GpuSlice x, GpuSlice out,
                    uint32_t T, float rope_theta);
    void encode_moe_router_only(const MoeWeights& w, GpuSlice x, uint32_t T, int top_k);
    void encode_moe_shared_only(const MoeWeights& w, GpuSlice x, uint32_t T);
    void encode_moe_router_and_shared(const MoeWeights& w, GpuSlice x, uint32_t T, int top_k,
                                      bool force_shared_down, bool& shared_down_done);
    void encode_moe_routed_and_reduce(const MoeWeights& w, GpuSlice ids_slice, GpuSlice x, GpuSlice out,
                                      uint32_t T, int top_k, bool shared_down_done,
                                      bool pregrouped_on_cpu = false);
    MoeWeights stage_ssd_moe_experts(int layer_idx, const MoeWeights& w, uint32_t T, int top_k,
                                     bool& pregrouped_on_cpu,
                                     const std::function<void()>& on_before_ssd_io = nullptr);
    void encode_moe(const MoeWeights& w, GpuSlice x, GpuSlice out, uint32_t T, int top_k);
    void encode_ple_gpu(const PleWeights& w, PleLayerState& st, GpuSlice H, uint32_t T);
    void encode_mtp_step(GpuSlice token_ids, GpuSlice H_io, uint32_t T, SequenceState& st,
                         bool compute_logits, GpuSlice argmax_dst);
};

} // namespace q4
