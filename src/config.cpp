#include "config.hpp"
#include "json.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace q4 {

static std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void parse_eos(const Json& j, std::vector<int32_t>& out) {
    if (j.is_int()) {
        int32_t id = static_cast<int32_t>(j.as_int());
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    } else if (j.is_array()) {
        for (const auto& item : j.as_array()) {
            if (item.is_int()) {
                int32_t id = static_cast<int32_t>(item.as_int());
                if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
            }
        }
    }
}

static void parse_quant_section(const Json& q, QuantSpec& def,
                                std::unordered_map<std::string, QuantSpec>& overrides) {
    if (!q.is_object()) return;
    if (q.contains("bits")) def.bits = static_cast<int>(q.at("bits").as_int());
    if (q.contains("group_size")) def.group_size = static_cast<int>(q.at("group_size").as_int(64));
    for (const auto& [k, v] : q.as_object()) {
        if (v.is_object() && v.contains("bits")) {
            QuantSpec spec;
            spec.bits = static_cast<int>(v.at("bits").as_int());
            spec.group_size = static_cast<int>(v.at("group_size").as_int(def.group_size));
            overrides[k] = spec;
        }
    }
}

QuantSpec Qwen4Config::quant_for(const std::string& module_path) const {
    auto it = quant_overrides.find(module_path);
    if (it != quant_overrides.end()) return it->second;
    // Try stripping or adding "language_model." prefix for mlx-lm / mlx-vlm compatibility.
    const std::string prefix = "language_model.";
    if (module_path.rfind(prefix, 0) == 0) {
        auto it2 = quant_overrides.find(module_path.substr(prefix.size()));
        if (it2 != quant_overrides.end()) return it2->second;
    } else {
        auto it2 = quant_overrides.find(prefix + module_path);
        if (it2 != quant_overrides.end()) return it2->second;
    }
    // Check alias for stacked block_inject_weight -> input_mix_weight_down
    size_t bi = module_path.find("block_inject_weight");
    if (bi != std::string::npos) {
        std::string alt = module_path;
        alt.replace(bi, std::string("block_inject_weight").size(), "input_mix_weight_down");
        auto it3 = quant_overrides.find(alt);
        if (it3 != quant_overrides.end()) return it3->second;
        if (alt.rfind(prefix, 0) == 0) {
            auto it4 = quant_overrides.find(alt.substr(prefix.size()));
            if (it4 != quant_overrides.end()) return it4->second;
        }
    }
    return default_quant;
}

Qwen4Config Qwen4Config::load_from_dir(const std::string& model_dir) {
    Json root = Json::parse(read_text_file(model_dir + "/config.json"));
    const Json& tc = root.contains("text_config") && root.at("text_config").is_object()
                         ? root.at("text_config")
                         : root;

    Qwen4Config cfg;
    cfg.model_type = root.at("model_type").is_string() ? root.at("model_type").as_string()
                                                       : tc.at("model_type").as_string();
    auto gi = [&](const char* k, int def) {
        return tc.contains(k) && tc.at(k).is_number() ? static_cast<int>(tc.at(k).as_int(def)) : def;
    };
    auto gi64 = [&](const char* k, int64_t def) {
        return tc.contains(k) && tc.at(k).is_number() ? tc.at(k).as_int(def) : def;
    };
    auto gf = [&](const char* k, float def) {
        return tc.contains(k) && tc.at(k).is_number() ? static_cast<float>(tc.at(k).as_double(def)) : def;
    };
    auto gb = [&](const char* k, bool def) {
        return tc.contains(k) && tc.at(k).is_bool() ? tc.at(k).as_bool(def) : def;
    };

    cfg.hidden_size = gi("hidden_size", 2048);
    cfg.num_hidden_layers = gi("num_hidden_layers", 40);
    cfg.vocab_size = gi("vocab_size", static_cast<int>(root.at("vocab_size").as_int(248320)));
    cfg.max_position_embeddings = gi("max_position_embeddings", 1048576);
    cfg.rms_norm_eps = gf("rms_norm_eps", 1e-6f);
    cfg.tie_word_embeddings = gb("tie_word_embeddings", root.at("tie_word_embeddings").as_bool(false));
    cfg.attention_bias = gb("attention_bias", false);

    cfg.hc_count = gi("hc_count", 4);
    cfg.hc_lowrank = gi("hc_lowrank", 256);
    cfg.full_attention_interval = gi("full_attention_interval", 4);

    cfg.linear_num_key_heads = gi("linear_num_key_heads", 16);
    cfg.linear_num_value_heads = gi("linear_num_value_heads", 32);
    cfg.linear_key_head_dim = gi("linear_key_head_dim", 128);
    cfg.linear_value_head_dim = gi("linear_value_head_dim", 128);
    cfg.linear_conv_kernel_dim = gi("linear_conv_kernel_dim", 4);
    if (tc.contains("output_gate_type") && tc.at("output_gate_type").is_string()) {
        cfg.output_gate_type = tc.at("output_gate_type").as_string();
    }

    cfg.num_attention_heads = gi("num_attention_heads", 16);
    cfg.num_key_value_heads = gi("num_key_value_heads", 2);
    cfg.head_dim = gi("head_dim", cfg.hidden_size / cfg.num_attention_heads);
    cfg.indexer_n_heads = gi("indexer_n_heads", 4);
    cfg.indexer_kv_heads = gi("indexer_kv_heads", 1);
    cfg.indexer_head_dim = gi("indexer_head_dim", 128);
    cfg.indexer_budget = gi("indexer_budget", 2048);
    cfg.indexer_compress_ratio = gi("indexer_compress_ratio", 4);

    cfg.partial_rotary_factor = gf("partial_rotary_factor", 0.25f);
    cfg.rope_theta = gf("rope_theta", 10000000.0f);
    if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
        const Json& rp = tc.at("rope_parameters");
        if (rp.contains("rope_theta")) cfg.rope_theta = static_cast<float>(rp.at("rope_theta").as_double(cfg.rope_theta));
        if (rp.contains("partial_rotary_factor")) {
            cfg.partial_rotary_factor = static_cast<float>(rp.at("partial_rotary_factor").as_double(cfg.partial_rotary_factor));
        }
    }

    cfg.num_experts = gi("num_experts", 256);
    cfg.num_experts_per_tok = gi("num_experts_per_tok", 8);
    cfg.moe_intermediate_size = gi("moe_intermediate_size", 512);
    cfg.shared_expert_intermediate_size = gi("shared_expert_intermediate_size", 512);
    cfg.norm_topk_prob = gb("norm_topk_prob", true);

    cfg.ple_embed_dim = gi("ple_embed_dim", cfg.hidden_size);
    cfg.ple_conv_kernel_size = gi("ple_conv_kernel_size", 4);
    cfg.ngram_size = gi("ngram_size", 3);
    cfg.heads_per_ngram = gi("heads_per_ngram", 8);
    cfg.ngram_vocab_size_base = gi64("ngram_vocab_size_base", 10000000);
    cfg.make_ngram_vocab_size_divisible_by = gi("make_ngram_vocab_size_divisible_by", 512);
    cfg.split_ngram_parts = gi("split_ngram_parts", 128);
    cfg.seed = gi64("seed", 1234);

    if (tc.contains("ple_layer_ids") && tc.at("ple_layer_ids").is_array()) {
        for (const auto& id : tc.at("ple_layer_ids").as_array()) {
            cfg.ple_layer_ids.push_back(static_cast<int>(id.as_int()));
        }
        std::sort(cfg.ple_layer_ids.begin(), cfg.ple_layer_ids.end());
    }

    cfg.is_linear_layer.resize(cfg.num_hidden_layers);
    if (tc.contains("layer_types") && tc.at("layer_types").is_array() &&
        static_cast<int>(tc.at("layer_types").size()) == cfg.num_hidden_layers) {
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            const std::string& kind = tc.at("layer_types")[i].as_string();
            cfg.is_linear_layer[i] = (kind == "linear_attention");
        }
    } else {
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            cfg.is_linear_layer[i] = ((i + 1) % cfg.full_attention_interval != 0);
        }
    }

    cfg.mtp_num_hidden_layers = gi("mtp_num_hidden_layers", 1);
    cfg.mtp_num_experts = gi("mtp_num_experts", 0);
    cfg.mtp_num_experts_per_tok = gi("mtp_num_experts_per_tok", 0);
    cfg.mtp_rope_theta = cfg.rope_theta;
    auto parse_mtp_section = [&](const Json& m) {
        if (!m.is_object()) return;
        if (m.contains("num_hidden_layers") && m.at("num_hidden_layers").is_number()) {
            cfg.mtp_num_hidden_layers = static_cast<int>(m.at("num_hidden_layers").as_int(cfg.mtp_num_hidden_layers));
        }
        if (m.contains("num_experts") && m.at("num_experts").is_number()) {
            cfg.mtp_num_experts = static_cast<int>(m.at("num_experts").as_int(cfg.mtp_num_experts));
        }
        if (m.contains("num_experts_per_tok") && m.at("num_experts_per_tok").is_number()) {
            cfg.mtp_num_experts_per_tok = static_cast<int>(m.at("num_experts_per_tok").as_int(cfg.mtp_num_experts_per_tok));
        }
        if (m.contains("rope_theta") && m.at("rope_theta").is_number()) {
            cfg.mtp_rope_theta = static_cast<float>(m.at("rope_theta").as_double(cfg.mtp_rope_theta));
        }
        if (m.contains("rope_parameters") && m.at("rope_parameters").is_object() &&
            m.at("rope_parameters").contains("rope_theta") && m.at("rope_parameters").at("rope_theta").is_number()) {
            cfg.mtp_rope_theta = static_cast<float>(m.at("rope_parameters").at("rope_theta").as_double(cfg.mtp_rope_theta));
        }
    };
    if (root.contains("mtp") && root.at("mtp").is_object()) {
        parse_mtp_section(root.at("mtp"));
    }
    if (&tc != &root && tc.contains("mtp") && tc.at("mtp").is_object()) {
        parse_mtp_section(tc.at("mtp"));
    }

    // Primary EOS for PLE shift-right must match text_config.eos_token_id first (as in Qwen4ExpNGramEmbedding).
    if (tc.contains("eos_token_id")) {
        const Json& te = tc.at("eos_token_id");
        if (te.is_int()) cfg.primary_eos_token_id = static_cast<int32_t>(te.as_int());
        else if (te.is_array() && te.size() > 0) cfg.primary_eos_token_id = static_cast<int32_t>(te[0].as_int());
        parse_eos(te, cfg.eos_token_ids);
    }
    if (root.contains("eos_token_id")) {
        if (cfg.eos_token_ids.empty()) {
            const Json& re = root.at("eos_token_id");
            if (re.is_int()) cfg.primary_eos_token_id = static_cast<int32_t>(re.as_int());
            else if (re.is_array() && re.size() > 0) cfg.primary_eos_token_id = static_cast<int32_t>(re[0].as_int());
        }
        parse_eos(root.at("eos_token_id"), cfg.eos_token_ids);
    }
    if (cfg.eos_token_ids.empty()) {
        cfg.eos_token_ids.push_back(cfg.primary_eos_token_id);
    }

    if (root.contains("quantization")) {
        parse_quant_section(root.at("quantization"), cfg.default_quant, cfg.quant_overrides);
    } else if (root.contains("quantization_config")) {
        parse_quant_section(root.at("quantization_config"), cfg.default_quant, cfg.quant_overrides);
    }
    return cfg;
}

Qwen4Config Qwen4Config::make_qwen4_35b_a3b_default() {
    Qwen4Config cfg;
    cfg.is_linear_layer.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        cfg.is_linear_layer[i] = ((i + 1) % 4 != 0);
    }
    cfg.ple_layer_ids = {2};
    cfg.eos_token_ids = {248044, 248046};
    cfg.primary_eos_token_id = 248044;
    cfg.default_quant = {4, 64};
    return cfg;
}

} // namespace q4
