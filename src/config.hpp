#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

struct QuantSpec {
    int bits = 0;       // 0 = unquantized, else 2,3,4,5,6,8
    int group_size = 64;
};

struct Qwen4Config {
    std::string model_type = "qwen4_moe";
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int vocab_size = 248320;
    int max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    bool tie_word_embeddings = false;
    bool attention_bias = false;

    // Hyper-Connection (Gated Residual)
    int hc_count = 4;
    int hc_lowrank = 256;

    // Hybrid layer types: true = linear_attention (GDN), false = qwen_sparse_attention (QSA)
    std::vector<bool> is_linear_layer;
    int full_attention_interval = 4;

    // Gated DeltaNet (GDN)
    int linear_num_key_heads = 16;
    int linear_num_value_heads = 32;
    int linear_key_head_dim = 128;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    std::string output_gate_type = "sigmoid"; // "sigmoid" or "silu"

    // Qwen Sparse Attention (QSA)
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;

    // Sparse MoE + Shared Expert
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Per-Layer N-gram Embedding (PLE)
    std::vector<int> ple_layer_ids; // 1-indexed as in config.json (e.g. [2] -> layer 1)
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 10000000;
    int make_ngram_vocab_size_divisible_by = 512;
    int split_ngram_parts = 128;
    int64_t seed = 1234;

    // Lightning MTP
    int mtp_num_hidden_layers = 1;
    int mtp_num_experts = 0;         // 0 => inherit num_experts
    int mtp_num_experts_per_tok = 0; // 0 => inherit num_experts_per_tok
    float mtp_rope_theta = 10000000.0f;

    // EOS tokens
    std::vector<int32_t> eos_token_ids;
    int32_t primary_eos_token_id = 248044;

    // MLX quantization config (default + per-module overrides)
    QuantSpec default_quant;
    std::unordered_map<std::string, QuantSpec> quant_overrides;

    int rotary_dim() const {
        return static_cast<int>(head_dim * partial_rotary_factor);
    }
    int block_topk() const {
        return indexer_budget / indexer_compress_ratio;
    }
    int ngram_heads() const {
        return (ngram_size - 1) * heads_per_ngram;
    }
    int ple_head_dim() const {
        return ple_embed_dim / ngram_heads();
    }
    int gdn_key_dim() const {
        return linear_num_key_heads * linear_key_head_dim;
    }
    int gdn_value_dim() const {
        return linear_num_value_heads * linear_value_head_dim;
    }
    int gdn_conv_dim() const {
        return 2 * gdn_key_dim() + gdn_value_dim();
    }
    int ple_index_for_layer(int layer_idx) const {
        for (size_t i = 0; i < ple_layer_ids.size(); ++i) {
            if (ple_layer_ids[i] == layer_idx + 1) return static_cast<int>(i);
        }
        return -1;
    }
    bool is_eos(int32_t tok) const {
        for (int32_t e : eos_token_ids) {
            if (e == tok) return true;
        }
        return false;
    }

    QuantSpec quant_for(const std::string& module_path) const;

    static Qwen4Config load_from_dir(const std::string& model_dir);
    static Qwen4Config make_qwen4_35b_a3b_default();
};

} // namespace q4
