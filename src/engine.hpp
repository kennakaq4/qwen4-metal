#pragma once

#include "model.hpp"
#include "prefix_cache.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4 {

struct GenerateParams {
    int max_tokens = 512;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed = 42;
    bool use_mtp = true;
    int mtp_depth = 3;          // speculative draft depth (1..6)
    bool adaptive_mtp = true;   // dynamically adjust depth from EWMA accept rate
    int prefill_chunk = 128;    // tokens per prefill chunk
    bool use_prefix_cache = true;
    std::vector<std::string> stop_strings;
    std::function<bool()> should_abort = nullptr; // checked at every prefill/MTP/decode boundary
};

struct GenerateMetrics {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int generated_tokens = 0;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    int mtp_cycles = 0;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    double mtp_accept_rate = 0.0;
    double mtp_tokens_per_step = 1.0;
    bool state_reused = false;
    PleStats ple_stats{};
    MoeSsdStats moe_ssd_stats{};
};

struct GenerateResult {
    std::vector<int32_t> tokens;
    std::string text;
    std::string finish_reason = "length"; // "stop", "length", or "abort"
    GenerateMetrics metrics;
};

// Callback invoked as each generated token is decoded. Return false to abort generation early.
using TokenCallback = std::function<bool(int32_t token_id, const std::string& piece)>;

class InferenceEngine {
public:
    InferenceEngine(Qwen4Model& model, const BpeTokenizer& tokenizer, PrefixSsdCache* prefix_cache = nullptr);

    GenerateResult generate_tokens(const std::vector<int32_t>& prompt_tokens,
                                   const GenerateParams& params,
                                   const TokenCallback& on_token = nullptr,
                                   size_t extra_ram_checkpoint = 0);

    GenerateResult generate_text(const std::string& prompt,
                                 const GenerateParams& params,
                                 const TokenCallback& on_token = nullptr);

    GenerateResult generate_chat(const std::vector<ChatMessage>& messages,
                                 const GenerateParams& params,
                                 bool enable_thinking = false,
                                 const TokenCallback& on_token = nullptr,
                                 const std::string& tools_prompt = "");

    const BpeTokenizer& tokenizer() const { return tok_; }
    uint64_t state_alloc_count() const { return state_alloc_count_; }

private:
    SequenceState& acquire_state(int needed_seq, bool& out_reused);

    Qwen4Model& model_;
    const BpeTokenizer& tok_;
    PrefixSsdCache* prefix_cache_ = nullptr;
    SequenceState pooled_state_;
    uint64_t state_alloc_count_ = 0;
};

} // namespace q4
