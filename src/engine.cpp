#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_map>

namespace q4 {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int32_t argmax_logits(const float* logits, int V) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<int32_t>(best);
}

// Apply repetition, presence, and frequency penalties to a mutable logit vector.
const float* prepare_logits(const float* raw_logits,
                            int V,
                            const GenerateParams& params,
                            std::unordered_map<int32_t, int>& rep_seen,
                            std::unordered_map<int32_t, int>& gen_counts,
                            const int32_t* extra_toks,
                            int extra_len,
                            std::vector<float>& scratch) {
    const bool use_rep = (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f);
    const bool use_pf = (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f);
    if (!use_rep && !use_pf) return raw_logits;

    scratch.resize(static_cast<size_t>(V));
    std::memcpy(scratch.data(), raw_logits, static_cast<size_t>(V) * sizeof(float));

    for (int i = 0; i < extra_len; ++i) {
        ++rep_seen[extra_toks[i]];
        ++gen_counts[extra_toks[i]];
    }

    if (use_rep) {
        const float rp = params.repetition_penalty;
        for (const auto& [id, cnt] : rep_seen) {
            if (cnt > 0 && id >= 0 && id < V) {
                float& v = scratch[static_cast<size_t>(id)];
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
        }
    }
    if (use_pf) {
        const float pp = params.presence_penalty;
        const float fp = params.frequency_penalty;
        for (const auto& [id, cnt] : gen_counts) {
            if (cnt > 0 && id >= 0 && id < V) {
                scratch[static_cast<size_t>(id)] -= pp + fp * static_cast<float>(cnt);
            }
        }
    }

    for (int i = 0; i < extra_len; ++i) {
        --rep_seen[extra_toks[i]];
        --gen_counts[extra_toks[i]];
    }
    return scratch.data();
}

// Compute filtered probability distribution over vocab for sampling & speculative rejection sampling.
void build_probs(const float* logits,
                 int V,
                 float temperature,
                 int top_k,
                 float top_p,
                 float min_p,
                 std::vector<float>& probs) {
    probs.resize(static_cast<size_t>(V));
    if (temperature <= 0.0f) {
        int32_t best = argmax_logits(logits, V);
        std::fill(probs.begin(), probs.end(), 0.0f);
        probs[static_cast<size_t>(best)] = 1.0f;
        return;
    }

    const float inv_t = 1.0f / temperature;
    float max_l = -3.4028234663852886e38f;
    int max_idx = 0;
    for (int i = 0; i < V; ++i) {
        float v = logits[i] * inv_t;
        if (v > max_l) {
            max_l = v;
            max_idx = i;
        }
    }

    const bool use_min_p = (min_p > 0.0f);
    const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
    auto desc_cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    // Collect top-K candidates if top_k > 0 and < V (much faster than sorting 248k elements!).
    if (top_k > 0 && top_k < V) {
        std::vector<std::pair<float, int>> top(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) top[i] = {logits[i] * inv_t, i};
        std::nth_element(top.begin(), top.begin() + top_k, top.end(), desc_cmp);
        top.resize(static_cast<size_t>(top_k));
        std::sort(top.begin(), top.end(), desc_cmp);

        // Convert to unnormalized exp(l_i - max_l); top[0].first == 1.0.
        for (auto& p : top) {
            p.first = std::exp(p.first - max_l);
        }

        // Apply min_p relative to max_prob (= 1.0 in unnormalized exp space).
        if (use_min_p) {
            size_t keep_min = 1;
            while (keep_min < top.size() && top[keep_min].first >= min_p) {
                ++keep_min;
            }
            top.resize(keep_min);
        }

        double sum = 0.0;
        for (const auto& p : top) sum += p.first;

        size_t keep = top.size();
        if (use_top_p) {
            double target = static_cast<double>(top_p) * sum;
            double cum = 0.0;
            for (size_t i = 0; i < top.size(); ++i) {
                cum += top[i].first;
                if (cum >= target) {
                    keep = i + 1;
                    break;
                }
            }
        }
        std::fill(probs.begin(), probs.end(), 0.0f);
        double keep_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) keep_sum += top[i].first;
        double inv_k = 1.0 / std::max(keep_sum, 1e-20);
        for (size_t i = 0; i < keep; ++i) {
            probs[static_cast<size_t>(top[i].second)] = static_cast<float>(top[i].first * inv_k);
        }
        return;
    }

    // top_k == 0 (or >= V): full-vocabulary softmax with min_p and/or top_p support.
    double total_sum = 0.0;
    for (int i = 0; i < V; ++i) {
        float e = std::exp(logits[i] * inv_t - max_l);
        probs[static_cast<size_t>(i)] = e;
        total_sum += e;
    }

    if (!use_min_p && !use_top_p) {
        float inv_s = static_cast<float>(1.0 / std::max(total_sum, 1e-20));
        for (int i = 0; i < V; ++i) probs[static_cast<size_t>(i)] *= inv_s;
        return;
    }

    if (use_min_p && !use_top_p) {
        double keep_sum = 0.0;
        for (int i = 0; i < V; ++i) {
            if (i == max_idx || probs[static_cast<size_t>(i)] >= min_p) {
                keep_sum += probs[static_cast<size_t>(i)];
            } else {
                probs[static_cast<size_t>(i)] = 0.0f;
            }
        }
        float inv_k = static_cast<float>(1.0 / std::max(keep_sum, 1e-20));
        for (int i = 0; i < V; ++i) probs[static_cast<size_t>(i)] *= inv_k;
        return;
    }

    // top_p is active (with or without min_p).
    std::vector<std::pair<float, int>> cand;
    double cand_total = 0.0;
    if (use_min_p) {
        cand.reserve(256);
        for (int i = 0; i < V; ++i) {
            float e = probs[static_cast<size_t>(i)];
            if (i == max_idx || e >= min_p) {
                cand.emplace_back(e, i);
                cand_total += e;
            }
        }
    } else {
        // Exact nucleus fast path: collect all entries >= 1e-5 * total_sum first; if their mass
        // already reaches top_p * total_sum, the nucleus cutoff is guaranteed to lie inside them.
        const double high_thresh = 1e-5 * total_sum;
        double high_sum = 0.0;
        cand.reserve(512);
        for (int i = 0; i < V; ++i) {
            float e = probs[static_cast<size_t>(i)];
            if (static_cast<double>(e) >= high_thresh) {
                cand.emplace_back(e, i);
                high_sum += e;
            }
        }
        cand_total = total_sum;
        if (high_sum < static_cast<double>(top_p) * total_sum) {
            cand.clear();
            cand.reserve(static_cast<size_t>(V));
            for (int i = 0; i < V; ++i) {
                cand.emplace_back(probs[static_cast<size_t>(i)], i);
            }
        }
    }

    std::sort(cand.begin(), cand.end(), desc_cmp);
    double target = static_cast<double>(top_p) * cand_total;
    double cum = 0.0;
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cum += cand[i].first;
        if (cum >= target) {
            keep = i + 1;
            break;
        }
    }
    std::fill(probs.begin(), probs.end(), 0.0f);
    double keep_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) keep_sum += cand[i].first;
    double inv_k = 1.0 / std::max(keep_sum, 1e-20);
    for (size_t i = 0; i < keep; ++i) {
        probs[static_cast<size_t>(cand[i].second)] = static_cast<float>(cand[i].first * inv_k);
    }
}

int32_t sample_from_probs(const std::vector<float>& probs, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng);
    double cum = 0.0;
    int last_nz = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            last_nz = static_cast<int>(i);
            cum += probs[i];
            if (r <= cum) return static_cast<int32_t>(i);
        }
    }
    return static_cast<int32_t>(last_nz);
}

int32_t sample_residual_probs(const std::vector<float>& p,
                              const std::vector<float>& q,
                              std::mt19937_64& rng) {
    double sum = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        float diff = p[i] - q[i];
        if (diff > 0.0f) sum += diff;
    }
    if (sum <= 1e-12) return sample_from_probs(p, rng);
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    double cum = 0.0;
    int last_nz = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        float diff = p[i] - q[i];
        if (diff > 0.0f) {
            last_nz = static_cast<int>(i);
            cum += diff;
            if (r <= cum) return static_cast<int32_t>(i);
        }
    }
    return static_cast<int32_t>(last_nz);
}

bool hit_stop_string(const std::string& text, const std::vector<std::string>& stops) {
    for (const auto& s : stops) {
        if (!s.empty() && text.size() >= s.size() &&
            text.compare(text.size() - s.size(), s.size(), s) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

InferenceEngine::InferenceEngine(Qwen4Model& model, const BpeTokenizer& tokenizer,
                                 PrefixSsdCache* prefix_cache)
    : model_(model), tok_(tokenizer), prefix_cache_(prefix_cache) {}

SequenceState& InferenceEngine::acquire_state(int needed_seq, bool& out_reused) {
    int target_seq = std::max(needed_seq, 256);
    bool need_mtp = model_.has_mtp();
    bool has_mtp_buf = (pooled_state_.mtp_qsa.max_seq > 0);
    bool compatible = (pooled_state_.max_seq >= target_seq) &&
                      (pooled_state_.kv_dtype == model_.kv_dtype()) &&
                      (pooled_state_.gdn_bf16 == model_.gdn_bf16()) &&
                      (!need_mtp || has_mtp_buf);
    if (compatible) {
        out_reused = true;
        return pooled_state_;
    }
    out_reused = false;
    int alloc_seq = std::max(target_seq, pooled_state_.max_seq * 2);
    int def_cap = std::min(model_.max_seq_default(), 2048);
    alloc_seq = std::max(alloc_seq, std::min(def_cap, std::max(target_seq, 512)));
    // Release old MTLBuffers BEFORE allocating new ones to prevent transient 2x peak RAM on 16GB Macs.
    pooled_state_ = SequenceState{};
    pooled_state_ = model_.create_state(alloc_seq);
    ++state_alloc_count_;
    return pooled_state_;
}

GenerateResult InferenceEngine::generate_tokens(const std::vector<int32_t>& prompt_tokens,
                                                const GenerateParams& params,
                                                const TokenCallback& on_token,
                                                size_t extra_ram_checkpoint) {
    GenerateResult out;
    if (prompt_tokens.empty() || params.max_tokens <= 0) return out;

    const auto& cfg = model_.config();
    const int V = cfg.vocab_size;
    const size_t HC_D = static_cast<size_t>(cfg.hc_count * cfg.hidden_size);
    const bool greedy = (params.temperature <= 0.0f);
    const bool has_penalties = (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f) ||
                               (params.presence_penalty != 0.0f) ||
                               (params.frequency_penalty != 0.0f);
    const bool fast_gpu_argmax = greedy && !has_penalties;
    const bool mtp_active = params.use_mtp && model_.has_mtp() && params.mtp_depth > 0;
    const int max_depth = std::clamp(params.mtp_depth, 1, 6);

    std::unordered_map<int32_t, int> rep_seen;
    std::unordered_map<int32_t, int> gen_counts;
    if (has_penalties) {
        rep_seen.reserve(prompt_tokens.size() + static_cast<size_t>(params.max_tokens));
        for (int32_t t : prompt_tokens) ++rep_seen[t];
    }
    std::vector<float> logit_scratch;

    int needed_seq = static_cast<int>(prompt_tokens.size()) + params.max_tokens + max_depth + 16;
    bool state_reused = false;
    SequenceState& st = acquire_state(needed_seq, state_reused);
    out.metrics.state_reused = state_reused;
    std::mt19937_64 rng(params.seed);

    auto t_start = Clock::now();
    out.metrics.prompt_tokens = static_cast<int>(prompt_tokens.size());

    // 1. Check Tiered SSD Prefix Cache (oMLX-style instant prefix restore!)
    size_t start_pos = 0;
    bool imported = false;
    if (params.use_prefix_cache && prefix_cache_ && prefix_cache_->enabled() && prompt_tokens.size() >= 2) {
        HybridStateBlob blob;
        size_t matched = prefix_cache_->load_longest_prefix(model_.config_hash(), prompt_tokens, blob);
        if (matched > 0) {
            model_.import_state(st, blob);
            start_pos = matched;
            out.metrics.cached_prefix_tokens = static_cast<int>(matched);
            imported = true;
        }
    }
    if (state_reused && !imported) {
        model_.reset_state(st, /*zero_gdn=*/true);
    }

    // 2. Chunked Prefill (captures tail-window pre-mixer hidden states to prime Lightning MTP!)
    // Always prime MTP on the recent tail (up to 1024 newly prefilled tokens) — including on long
    // Claude Code prompts (>4096t) and Prefix Cache hits (start_pos > 0) — so MTP QSA sees recent context!
    constexpr size_t kMtpPrimeWindow = 1024;
    const size_t prime_end = (prompt_tokens.size() > 1) ? (prompt_tokens.size() - 1) : 0;
    const size_t prime_start = (prime_end > kMtpPrimeWindow)
                                   ? std::max(start_pos, prime_end - kMtpPrimeWindow)
                                   : start_pos;
    const bool do_mtp_prime = mtp_active && (prime_end > prime_start);
    std::vector<float> mtp_prime_H;
    if (do_mtp_prime) {
        mtp_prime_H.reserve((prime_end - prime_start) * HC_D);
    }

    int chunk_sz = std::max(1, params.prefill_chunk);
    ForwardResult last_prefill{};
    std::vector<float> last_H(HC_D);
    const bool save_cache = params.use_prefix_cache && prefix_cache_ &&
                            prefix_cache_->enabled() && prompt_tokens.size() >= 16;
    const bool use_extra_ckpt = save_cache && prefix_cache_->ram_enabled() &&
                                extra_ram_checkpoint >= 16 && extra_ram_checkpoint < prompt_tokens.size() - 1;

    size_t pos = start_pos;
    while (pos < prompt_tokens.size()) {
        if (params.should_abort && params.should_abort()) {
            out.finish_reason = "abort";
            out.metrics.ple_stats = model_.ple_stats();
            out.metrics.moe_ssd_stats = model_.moe_ssd_stats();
            return out;
        }
        size_t next_pos = std::min<size_t>(pos + static_cast<size_t>(chunk_sz), prompt_tokens.size());
        if (save_cache && pos < prompt_tokens.size() - 1) {
            size_t next_blk = PrefixSsdCache::next_checkpoint(pos);
            if (next_blk < next_pos) next_pos = next_blk;
            if (use_extra_ckpt && extra_ram_checkpoint > pos && extra_ram_checkpoint < next_pos) {
                next_pos = extra_ram_checkpoint;
            }
            if (next_pos == prompt_tokens.size()) next_pos = prompt_tokens.size() - 1;
        }
        int cur = static_cast<int>(next_pos - pos);
        bool is_last_chunk = (next_pos == prompt_tokens.size());
        last_prefill = model_.forward(
            prompt_tokens.data() + pos, cur, st,
            /*compute_all_logits=*/false,
            /*capture_verify_snapshots=*/false,
            /*compute_gpu_argmax=*/is_last_chunk && fast_gpu_argmax,
            /*stop_after_layers=*/-1,
            /*compute_logits=*/is_last_chunk);

        if (do_mtp_prime && next_pos > prime_start && pos < prime_end) {
            size_t cap_lo = std::max(pos, prime_start);
            size_t cap_hi = std::min(next_pos, prime_end);
            size_t count = cap_hi - cap_lo;
            size_t src_off = (cap_lo - pos) * HC_D;
            size_t old_sz = mtp_prime_H.size();
            mtp_prime_H.resize(old_sz + count * HC_D);
            std::memcpy(mtp_prime_H.data() + old_sz, last_prefill.pre_mixer_H + src_off,
                        count * HC_D * sizeof(float));
        }
        if (is_last_chunk) {
            std::memcpy(last_H.data(),
                        last_prefill.pre_mixer_H + static_cast<size_t>(cur - 1) * HC_D,
                        HC_D * sizeof(float));
        }
        pos = next_pos;

        // Save prefix snapshots at adaptive checkpoints (64/512/1024), prompt_len - 1, and pre-<think> RAM boundary.
        if (save_cache && !is_last_chunk && pos > start_pos) {
            bool is_ssd_ckpt = PrefixSsdCache::is_checkpoint(pos) || (pos == prompt_tokens.size() - 1);
            bool is_ram_only = use_extra_ckpt && (pos == extra_ram_checkpoint) && !is_ssd_ckpt;
            if (is_ssd_ckpt || is_ram_only) {
                std::vector<int32_t> prefix(prompt_tokens.begin(), prompt_tokens.begin() + static_cast<ptrdiff_t>(pos));
                HybridStateBlob snap = model_.export_state(st, prefix);
                prefix_cache_->save(snap, /*persist_to_ssd=*/is_ssd_ckpt);
            }
        }
    }

    if (params.should_abort && params.should_abort()) {
        out.finish_reason = "abort";
        out.metrics.ple_stats = model_.ple_stats();
        return out;
    }

    // Sample first generated token t_0!
    std::vector<float> probs;
    int32_t next_tok = 0;
    if (fast_gpu_argmax) {
        next_tok = last_prefill.argmax_token;
    } else {
        const float* lg = prepare_logits(last_prefill.logits, V, params, rep_seen, gen_counts, nullptr, 0, logit_scratch);
        if (greedy) {
            next_tok = argmax_logits(lg, V);
        } else {
            build_probs(lg, V, params.temperature, params.top_k, params.top_p, params.min_p, probs);
            next_tok = sample_from_probs(probs, rng);
        }
    }

    auto t_first = Clock::now();
    out.metrics.prefill_ms = elapsed_ms(t_start, t_first);
    out.metrics.ttft_ms = out.metrics.prefill_ms;
    int prefilled_new = static_cast<int>(prompt_tokens.size() - start_pos);
    if (out.metrics.prefill_ms > 0.0) {
        out.metrics.prefill_tok_s = (prefilled_new * 1000.0) / out.metrics.prefill_ms;
    }

    Utf8StreamDecoder utf8_dec;
    bool client_aborted = false;
    auto flush_utf8 = [&]() {
        std::string rem = utf8_dec.flush();
        if (!rem.empty()) {
            out.text += rem;
            if (on_token && !client_aborted) {
                on_token(-1, rem);
            }
        }
    };

    auto emit_token = [&](int32_t tok_id) -> bool {
        if (cfg.is_eos(tok_id)) {
            out.finish_reason = "stop";
            return false;
        }
        out.tokens.push_back(tok_id);
        if (has_penalties) {
            ++rep_seen[tok_id];
            ++gen_counts[tok_id];
        }
        if (tok_.is_loaded()) {
            std::string raw = tok_.decode_token(tok_id, false);
            std::string piece = utf8_dec.push(raw);
            if (!piece.empty()) {
                out.text += piece;
                if (on_token && !on_token(tok_id, piece)) {
                    client_aborted = true;
                    out.finish_reason = "stop";
                    return false;
                }
            }
        } else if (on_token && !on_token(tok_id, "")) {
            client_aborted = true;
            out.finish_reason = "stop";
            return false;
        }
        if (hit_stop_string(out.text, params.stop_strings)) {
            out.finish_reason = "stop";
            return false;
        }
        if (static_cast<int>(out.tokens.size()) >= params.max_tokens) {
            out.finish_reason = "length";
            return false;
        }
        return true;
    };

    std::vector<int32_t> fed_tokens = prompt_tokens;
    auto save_ram_l1_tail = [&]() {
        if (params.use_prefix_cache && prefix_cache_ && prefix_cache_->ram_enabled() &&
            fed_tokens.size() >= 16 && fed_tokens.size() == static_cast<size_t>(st.num_tokens)) {
            HybridStateBlob snap = model_.export_state(st, fed_tokens);
            prefix_cache_->save(snap, /*persist_to_ssd=*/false);
        }
    };

    if (!emit_token(next_tok)) {
        flush_utf8();
        save_ram_l1_tail();
        out.metrics.generated_tokens = static_cast<int>(out.tokens.size());
        out.metrics.ple_stats = model_.ple_stats();
        out.metrics.moe_ssd_stats = model_.moe_ssd_stats();
        return out;
    }

    auto t_decode_start = Clock::now();

    // 3A. Plain single-token decode path (when MTP is disabled or unavailable)
    if (!mtp_active) {
        int32_t cur_tok = next_tok;
        while (static_cast<int>(out.tokens.size()) < params.max_tokens) {
            if (params.should_abort && params.should_abort()) {
                client_aborted = true;
                out.finish_reason = "abort";
                break;
            }
            ForwardResult r = model_.forward(&cur_tok, 1, st, false, false, fast_gpu_argmax);
            fed_tokens.push_back(cur_tok);
            if (fast_gpu_argmax) {
                cur_tok = r.argmax_token;
            } else {
                const float* lg = prepare_logits(r.logits, V, params, rep_seen, gen_counts, nullptr, 0, logit_scratch);
                if (greedy) {
                    cur_tok = argmax_logits(lg, V);
                } else {
                    build_probs(lg, V, params.temperature, params.top_k, params.top_p, params.min_p, probs);
                    cur_tok = sample_from_probs(probs, rng);
                }
            }
            if (!emit_token(cur_tok)) break;
        }
    } else {
        // 3B. Lightning MTP Speculative Decoding Loop!
        // Prime MTP QSA cache with recent prompt pairs (H[prime_start..prime_end-1], prompt[prime_start+1..prime_end]).
        if (do_mtp_prime && prime_end > prime_start) {
            size_t prime_len = prime_end - prime_start;
            size_t p_off = 0;
            while (p_off < prime_len) {
                if (params.should_abort && params.should_abort()) {
                    client_aborted = true;
                    out.finish_reason = "abort";
                    break;
                }
                int c = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk_sz), prime_len - p_off));
                model_.mtp_forward(mtp_prime_H.data() + p_off * HC_D,
                                   prompt_tokens.data() + prime_start + p_off + 1,
                                   c, st, /*compute_logits=*/false, /*compute_gpu_argmax=*/false);
                p_off += static_cast<size_t>(c);
            }
        }

        // Committed fold buffers: initially fold (H[N-1], t_0) -> predicts draft d_1!
        std::vector<float> fold_H = last_H;
        std::vector<int32_t> fold_toks = {next_tok};
        int32_t cur_main = next_tok;

        int cur_depth = max_depth;
        double ewma_accept = 0.7;
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        while (!client_aborted && static_cast<int>(out.tokens.size()) < params.max_tokens) {
            if (params.should_abort && params.should_abort()) {
                client_aborted = true;
                out.finish_reason = "abort";
                break;
            }
            int remaining = params.max_tokens - static_cast<int>(out.tokens.size());
            int depth = std::min(cur_depth, remaining);
            if (depth <= 0) break;

            std::vector<int32_t> drafts;
            std::vector<std::vector<float>> draft_probs;

            if (fast_gpu_argmax) {
                // Fast path: encode ALL `depth` greedy MTP draft steps in ONE Metal command buffer!
                drafts = model_.mtp_draft_greedy(fold_H.data(), fold_toks.data(),
                                                 static_cast<int>(fold_toks.size()), depth, st);
            } else {
                // Step 1: Fold newly committed (fold_H, fold_toks) into MTP cache -> draft d_1!
                std::vector<float> h_mtp_cur;
                ForwardResult mres = model_.mtp_forward(
                    fold_H.data(), fold_toks.data(), static_cast<int>(fold_toks.size()),
                    st, /*compute_logits=*/true, /*compute_gpu_argmax=*/false, &h_mtp_cur);
                int committed_mtp_offset = st.mtp_qsa.seq_len;

                std::vector<float> h_chain(HC_D);
                std::memcpy(h_chain.data(),
                            h_mtp_cur.data() + (fold_toks.size() - 1) * HC_D,
                            HC_D * sizeof(float));

                drafts.reserve(static_cast<size_t>(depth));
                if (!greedy) draft_probs.reserve(static_cast<size_t>(depth));

                for (int j = 0; j < depth; ++j) {
                    const float* lg = prepare_logits(mres.logits, V, params, rep_seen, gen_counts,
                                                     drafts.data(), j, logit_scratch);
                    int32_t d_tok = 0;
                    if (greedy) {
                        d_tok = argmax_logits(lg, V);
                    } else {
                        std::vector<float> dp;
                        build_probs(lg, V, params.temperature, params.top_k, params.top_p, params.min_p, dp);
                        d_tok = sample_from_probs(dp, rng);
                        draft_probs.push_back(std::move(dp));
                    }
                    drafts.push_back(d_tok);
                    if (j + 1 == depth) break;

                    std::vector<float> next_h;
                    mres = model_.mtp_forward(h_chain.data(), &d_tok, 1, st,
                                              /*compute_logits=*/true, /*compute_gpu_argmax=*/false,
                                              &next_h);
                    h_chain = std::move(next_h);
                }
                model_.rollback_mtp_cache(st, committed_mtp_offset);
            }

            // Step 2: Single batched backbone verify pass on [cur_main, d_1, ..., d_D]!
            std::vector<int32_t> verify_toks;
            verify_toks.reserve(static_cast<size_t>(depth + 1));
            verify_toks.push_back(cur_main);
            verify_toks.insert(verify_toks.end(), drafts.begin(), drafts.end());
            int verify_T = static_cast<int>(verify_toks.size());

            ForwardResult vres = model_.forward(
                verify_toks.data(), verify_T, st,
                /*compute_all_logits=*/true,
                /*capture_verify_snapshots=*/true,
                /*compute_gpu_argmax=*/fast_gpu_argmax);

            // Step 3: Exact acceptance check (greedy exact match OR stochastic rejection sampling).
            int accepted = 0;
            int32_t bonus_or_fix = 0;
            if (greedy) {
                for (int j = 0; j < depth; ++j) {
                    int32_t target_tok = 0;
                    if (fast_gpu_argmax) {
                        target_tok = vres.argmax_tokens[static_cast<size_t>(j)];
                    } else {
                        const float* lg = prepare_logits(vres.logits + static_cast<size_t>(j) * V, V, params,
                                                         rep_seen, gen_counts, drafts.data(), j, logit_scratch);
                        target_tok = argmax_logits(lg, V);
                    }
                    if (target_tok == drafts[static_cast<size_t>(j)]) {
                        ++accepted;
                    } else {
                        bonus_or_fix = target_tok;
                        break;
                    }
                }
                if (accepted == depth) {
                    if (fast_gpu_argmax) {
                        bonus_or_fix = vres.argmax_tokens[static_cast<size_t>(depth)];
                    } else {
                        const float* lg = prepare_logits(vres.logits + static_cast<size_t>(depth) * V, V, params,
                                                         rep_seen, gen_counts, drafts.data(), depth, logit_scratch);
                        bonus_or_fix = argmax_logits(lg, V);
                    }
                }
            } else {
                std::vector<float> target_p;
                bool rejected = false;
                for (int j = 0; j < depth; ++j) {
                    const float* row_logits = prepare_logits(vres.logits + static_cast<size_t>(j) * V, V, params,
                                                             rep_seen, gen_counts, drafts.data(), j, logit_scratch);
                    build_probs(row_logits, V, params.temperature, params.top_k, params.top_p, params.min_p, target_p);
                    int32_t d_tok = drafts[static_cast<size_t>(j)];
                    float pj = target_p[static_cast<size_t>(d_tok)];
                    float qj = draft_probs[static_cast<size_t>(j)][static_cast<size_t>(d_tok)];
                    double accept_prob = (qj > 0.0f) ? std::min(1.0, static_cast<double>(pj) / qj) : 1.0;
                    if (u01(rng) < accept_prob) {
                        ++accepted;
                    } else {
                        bonus_or_fix = sample_residual_probs(target_p, draft_probs[static_cast<size_t>(j)], rng);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    const float* row_logits = prepare_logits(vres.logits + static_cast<size_t>(depth) * V, V, params,
                                                             rep_seen, gen_counts, drafts.data(), depth, logit_scratch);
                    build_probs(row_logits, V, params.temperature, params.top_k, params.top_p, params.min_p, target_p);
                    bonus_or_fix = sample_from_probs(target_p, rng);
                }
            }

            // Step 4: Roll back GDN + PLE + QSA states to exact accepted prefix!
            model_.rollback_speculative(st, verify_T, accepted);
            fed_tokens.push_back(cur_main);
            for (int j = 0; j < accepted; ++j) fed_tokens.push_back(drafts[static_cast<size_t>(j)]);

            out.metrics.mtp_cycles += 1;
            out.metrics.mtp_drafted += depth;
            out.metrics.mtp_accepted += accepted;

            // Adaptive draft depth controller (oMLX-inspired).
            if (params.adaptive_mtp) {
                double step_rate = static_cast<double>(accepted) / static_cast<double>(depth);
                ewma_accept = 0.7 * ewma_accept + 0.3 * step_rate;
                if (ewma_accept < 0.25 && cur_depth > 1) --cur_depth;
                else if (ewma_accept > 0.55 && cur_depth < max_depth) ++cur_depth;
            }

            // Step 5: Prepare next cycle's MTP fold BEFORE emitting (uses vres.pre_mixer_H).
            fold_H.resize(static_cast<size_t>(accepted + 1) * HC_D);
            std::memcpy(fold_H.data(), vres.pre_mixer_H, static_cast<size_t>(accepted + 1) * HC_D * sizeof(float));
            fold_toks.clear();
            fold_toks.reserve(static_cast<size_t>(accepted + 1));

            bool keep_going = true;
            for (int j = 0; j < accepted; ++j) {
                int32_t tok = drafts[static_cast<size_t>(j)];
                fold_toks.push_back(tok);
                if (!emit_token(tok)) {
                    keep_going = false;
                    break;
                }
            }
            if (!keep_going) break;

            fold_toks.push_back(bonus_or_fix);
            if (!emit_token(bonus_or_fix)) break;
            cur_main = bonus_or_fix;
        }
    }

    flush_utf8();
    // Save exact post-generation state into RAM L1 (zero SSD I/O!) so multi-turn agents (Claude Code)
    // skip prefilling the entire previous conversation + assistant turn on the very next request!
    save_ram_l1_tail();

    auto t_end = Clock::now();
    out.metrics.generated_tokens = static_cast<int>(out.tokens.size());
    out.metrics.decode_ms = elapsed_ms(t_decode_start, t_end);
    int decode_toks = std::max(0, out.metrics.generated_tokens - 1);
    if (out.metrics.decode_ms > 0.0 && decode_toks > 0) {
        out.metrics.decode_tok_s = (decode_toks * 1000.0) / out.metrics.decode_ms;
    }
    if (out.metrics.mtp_drafted > 0) {
        out.metrics.mtp_accept_rate =
            static_cast<double>(out.metrics.mtp_accepted) / static_cast<double>(out.metrics.mtp_drafted);
    }
    if (out.metrics.mtp_cycles > 0) {
        out.metrics.mtp_tokens_per_step =
            static_cast<double>(out.metrics.mtp_accepted + out.metrics.mtp_cycles) /
            static_cast<double>(out.metrics.mtp_cycles);
    }
    out.metrics.ple_stats = model_.ple_stats();
    out.metrics.moe_ssd_stats = model_.moe_ssd_stats();
    return out;
}

GenerateResult InferenceEngine::generate_text(const std::string& prompt,
                                              const GenerateParams& params,
                                              const TokenCallback& on_token) {
    auto ids = tok_.encode(prompt, true);
    return generate_tokens(ids, params, on_token);
}

GenerateResult InferenceEngine::generate_chat(const std::vector<ChatMessage>& messages,
                                              const GenerateParams& params,
                                              bool enable_thinking,
                                              const TokenCallback& on_token,
                                              const std::string& tools_prompt) {
    std::string formatted = tok_.format_chat(messages, true, enable_thinking, tools_prompt);
    auto ids = tok_.encode(formatted, true);
    size_t extra_ckpt = 0;
    // When !enable_thinking, Qwen ChatML appends "<think>\n\n</think>\n\n" to the generation prompt,
    // which is stripped on the next turn's history. Checkpoint the exact pre-<think> boundary in RAM L1
    // so multi-turn non-thinking chats still get ~100% prefix hits instead of falling back to stride!
    if (!enable_thinking && params.use_prefix_cache && prefix_cache_ && prefix_cache_->ram_enabled()) {
        std::string pre_think = tok_.format_chat(messages, true, true, tools_prompt);
        auto pre_ids = tok_.encode(pre_think, true);
        if (pre_ids.size() >= 16 && pre_ids.size() < ids.size() &&
            std::memcmp(pre_ids.data(), ids.data(), pre_ids.size() * sizeof(int32_t)) == 0) {
            extra_ckpt = pre_ids.size();
        }
    }
    return generate_tokens(ids, params, on_token, extra_ckpt);
}

} // namespace q4
