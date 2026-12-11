#include "config.hpp"
#include "engine.hpp"
#include "json.hpp"
#include "metal_runtime.hpp"
#include "model.hpp"
#include "prefix_cache.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

q4::HttpServer* g_server = nullptr;
void handle_sigint(int) {
    if (g_server) g_server->stop();
}

void print_usage() {
    std::fprintf(stderr,
        "q4engine — Specialized Apple Silicon Metal Inference Engine for Qwen4-35B-A3B\n"
        "           (oMLX-inspired: SSD PLE Offload, Lightning MTP, 2-Tier RAM/SSD Prefix Cache)\n\n"
        "Usage:\n"
        "  q4engine run   --model <dir> [--prompt <text>] [--max-tokens 512] [--temp 0.0]\n"
        "                 [--top-p 0.95] [--top-k 40] [--min-p 0.0]\n"
        "                 [--repetition-penalty 1.0] [--presence-penalty 0.0] [--frequency-penalty 0.0]\n"
        "                 [--seed 42] [--mtp | --no-mtp] [--mtp-depth 3]\n"
        "                 [--ple-ssd | --ple-ram] [--ple-cache-mb 256]\n"
        "                 [--moe-ssd | --moe-ram | --moe-ssd-layers <N>] [--moe-cache-mb 512] [--ram-budget-gb <G>] [--cmd-layers <N>]\n"
        "                 [--max-seq 16384] [--prefill-chunk 128] [--kv-q8 | --kv-f32] [--gdn-bf16]\n"
        "                 [--cache-dir <dir>] [--cache-max-gb 16.0] [--ram-cache-mb <MB>] [--thinking]\n"
        "  q4engine serve --model <dir> [--host 127.0.0.1] [--port 8080]\n"
        "                 [--cache-dir <dir>] [--cache-max-gb 16.0] [--ram-cache-mb <MB>] [--thinking]\n"
        "                 [--max-seq 16384] [--prefill-chunk 128] [--kv-q8 | --kv-f32] [--gdn-bf16]\n"
        "                 [--mtp | --no-mtp] [--mtp-depth 3] [--ple-ssd | --ple-ram] [--ple-cache-mb 256]\n"
        "                 [--moe-ssd | --moe-ram | --moe-ssd-layers <N>] [--moe-cache-mb 512] [--ram-budget-gb <G>] [--cmd-layers <N>]\n"
        "  q4engine bench [--layers 40] [--steps 12] [--mtp-depth 3] [--kv-q8] [--gdn-bf16]\n"
        "  q4engine verify-fixture --model <dir> --tokens <csv> [--chunks <csv>]\n"
        "                 [--stop-layers <N>] [--out-dir <dir>] [--kv-q8 | --kv-f32] [--gdn-bf16] [--ple-ram]\n"
        "                 [--gen-tokens <N>] [--mtp | --no-mtp] [--mtp-depth 3]\n"
        "                 [--cache-dir <dir>] [--cache-max-gb 16.0] [--ram-cache-mb <MB>] [--dump-config]\n");
}

uint64_t gb_to_bytes(double gb) {
    if (gb <= 0.0) return 0ULL;
    double bytes = gb * 1024.0 * 1024.0 * 1024.0;
    uint64_t out = static_cast<uint64_t>(bytes);
    return out == 0ULL ? 1ULL : out;
}

std::vector<int32_t> parse_csv_ints(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<int32_t>(std::stol(item)));
    }
    return out;
}

void write_bin(const std::string& path, const void* data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write file: " + path);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
}

int cmd_bench(int argc, char** argv) {
    int layers = 40;
    int steps = 12;
    int mtp_depth = 3;
    q4::KvCacheDType kv_dtype = q4::KvCacheDType::BF16;
    bool gdn_bf16 = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--mtp-depth" && i + 1 < argc) mtp_depth = std::atoi(argv[++i]);
        else if (a == "--kv-q8") kv_dtype = q4::KvCacheDType::Q8;
        else if (a == "--gdn-bf16") gdn_bf16 = true;
    }

    q4::MetalRuntime rt;
    std::printf("GPU: %s (recommended working set: %.2f GB)\n",
                rt.device_name().c_str(),
                static_cast<double>(rt.recommended_working_set_bytes()) / (1024.0 * 1024.0 * 1024.0));

    q4::Qwen4Config cfg = q4::Qwen4Config::make_qwen4_35b_a3b_default();
    cfg.num_hidden_layers = layers;
    cfg.is_linear_layer.resize(layers);
    for (int i = 0; i < layers; ++i) cfg.is_linear_layer[i] = ((i + 1) % 4 != 0);

    q4::Qwen4Model model(rt);
    auto t0 = Clock::now();
    model.load_synthetic_benchmark(cfg, 4096, kv_dtype, gdn_bf16);
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("Synthetic Qwen4-35B-A3B (%d layers, 4bit/8bit mixed, 256 experts top-8) ready in %.1f ms\n",
                layers, load_ms);

    q4::SequenceState st = model.create_state(2048);
    std::vector<int32_t> prompt(16, 42);
    // Warmup prefill + decode
    model.forward(prompt.data(), static_cast<int>(prompt.size()), st, false, false, true);
    int32_t tok = 100;
    model.forward(&tok, 1, st, false, false, true);

    // 1. Decode T=1 benchmark
    auto d0 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        model.forward(&tok, 1, st, false, false, true);
    }
    double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count() / steps;

    // 2. Lightning MTP verify T = mtp_depth + 1 benchmark (realistic diverse token IDs)
    int verify_T = mtp_depth + 1;
    std::vector<int32_t> vtoks(static_cast<size_t>(verify_T));
    for (int i = 0; i < verify_T; ++i) vtoks[static_cast<size_t>(i)] = 100 + i * 17;
    auto v0 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        model.forward(vtoks.data(), verify_T, st, true, true, true);
        model.rollback_speculative(st, verify_T, 0);
    }
    double verify_rb_ms = std::chrono::duration<double, std::milli>(Clock::now() - v0).count() / steps;

    auto v1 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        model.forward(vtoks.data(), verify_T, st, true, true, true);
        model.rollback_speculative(st, verify_T, verify_T - 1);
    }
    double verify_full_ms = std::chrono::duration<double, std::milli>(Clock::now() - v1).count() / steps;

    // 3. Lightning MTP batched greedy draft benchmark (all `mtp_depth` drafts in 1 Metal command buffer!)
    std::vector<float> dummy_H(static_cast<size_t>(cfg.hc_count * cfg.hidden_size), 0.1f);
    model.mtp_draft_greedy(dummy_H.data(), &tok, 1, mtp_depth, st);
    model.rollback_mtp_cache(st, 0);
    auto m0 = Clock::now();
    for (int s = 0; s < steps; ++s) {
        model.mtp_draft_greedy(dummy_H.data(), &tok, 1, mtp_depth, st);
        model.rollback_mtp_cache(st, 0);
    }
    double mtp_batch_ms = std::chrono::duration<double, std::milli>(Clock::now() - m0).count() / steps;
    double mtp_step_ms = mtp_batch_ms / std::max(1, mtp_depth);

    // 4. Prefill T=32 and T=64 benchmarks (diverse token IDs, warmed up)
    std::vector<int32_t> pf32(32);
    for (int i = 0; i < 32; ++i) pf32[static_cast<size_t>(i)] = 42 + i * 13;
    model.reset_state(st);
    model.forward(pf32.data(), 32, st, false, false, true); // warmup
    model.reset_state(st);
    auto p0 = Clock::now();
    model.forward(pf32.data(), 32, st, false, false, true);
    double pf32_ms = std::chrono::duration<double, std::milli>(Clock::now() - p0).count();

    std::vector<int32_t> pf64(64);
    for (int i = 0; i < 64; ++i) pf64[static_cast<size_t>(i)] = 42 + i * 13;
    model.reset_state(st);
    model.forward(pf64.data(), 64, st, false, false, false, -1, false); // warmup
    model.reset_state(st);
    auto p64 = Clock::now();
    model.forward(pf64.data(), 64, st, false, false, false, -1, false);
    double pf64_ms = std::chrono::duration<double, std::milli>(Clock::now() - p64).count();

    std::vector<int32_t> pf128(128);
    for (int i = 0; i < 128; ++i) pf128[static_cast<size_t>(i)] = 42 + i * 13;
    model.reset_state(st);
    model.forward(pf128.data(), 128, st, false, false, false, -1, false); // warmup
    model.reset_state(st);
    auto p128 = Clock::now();
    model.forward(pf128.data(), 128, st, false, false, false, -1, false);
    double pf128_ms = std::chrono::duration<double, std::milli>(Clock::now() - p128).count();

    double base_tok_s = 1000.0 / decode_ms;
    // Expected verify latency blends full-accept (0 rollback) and partial rollback proportionally:
    double cycle_50 = (0.50 * verify_rb_ms + 0.50 * verify_full_ms) + mtp_depth * mtp_step_ms;
    double cycle_70 = (0.30 * verify_rb_ms + 0.70 * verify_full_ms) + mtp_depth * mtp_step_ms;
    double cycle_85 = (0.15 * verify_rb_ms + 0.85 * verify_full_ms) + mtp_depth * mtp_step_ms;
    double eff_50 = ((1.0 + 0.50 * mtp_depth) * 1000.0) / cycle_50;
    double eff_70 = ((1.0 + 0.70 * mtp_depth) * 1000.0) / cycle_70;
    double eff_85 = ((1.0 + 0.85 * mtp_depth) * 1000.0) / cycle_85;

    std::printf("\n--- Qwen4-35B-A3B Metal Kernel Benchmark (%s) ---\n", rt.device_name().c_str());
    std::printf("Prefill (T=32, last+head): %7.2f ms  (%.1f tok/s)\n", pf32_ms, 32000.0 / pf32_ms);
    std::printf("Prefill (T=64, mid chunk): %7.2f ms  (%.1f tok/s)\n", pf64_ms, 64000.0 / pf64_ms);
    std::printf("Prefill (T=128,mid chunk): %7.2f ms  (%.1f tok/s)\n", pf128_ms, 128000.0 / pf128_ms);
    std::printf("Decode  (T=1, MTP off):    %7.2f ms  (%.2f tok/s)\n", decode_ms, base_tok_s);
    std::printf("Verify  (T=%d, full/rb):    %7.2f / %.2f ms  (%.2fx T=1 latency for %d tokens!)\n",
                verify_T, verify_full_ms, verify_rb_ms, verify_full_ms / decode_ms, verify_T);
    std::printf("MTP Head (1 draft step):   %7.2f ms\n", mtp_step_ms);
    std::printf("Effective MTP (depth=%d) tok/s:\n", mtp_depth);
    std::printf("  @ 50%% accept (%.2f tok/step): %.2f tok/s (%.2fx)\n", 1.0 + 0.5 * mtp_depth, eff_50, eff_50 / base_tok_s);
    std::printf("  @ 70%% accept (%.2f tok/step): %.2f tok/s (%.2fx)\n", 1.0 + 0.7 * mtp_depth, eff_70, eff_70 / base_tok_s);
    std::printf("  @ 85%% accept (%.2f tok/step): %.2f tok/s (%.2fx)\n", 1.0 + 0.85 * mtp_depth, eff_85, eff_85 / base_tok_s);
    return 0;
}

int cmd_verify_fixture(int argc, char** argv) {
    std::string model_dir, out_dir, cache_dir;
    std::vector<int32_t> tokens, chunks;
    int stop_layers = -1;
    int gen_tokens = 0;
    int mtp_depth = 3;
    q4::KvCacheDType kv_dtype = q4::KvCacheDType::BF16;
    bool gdn_bf16 = false;
    bool ple_ssd = true;
    bool use_mtp = false;
    bool dump_config = false;
    double cache_max_gb = 16.0;
    int64_t ram_cache_mb = 0;
    int moe_ssd_layers = -1;
    size_t moe_cache_mb = 64;
    int cmd_layers = 0;
    int repeat_gen = 1;
    int abort_after_calls = -1;
    q4::GenerateParams gp_overrides;
    gp_overrides.temperature = 0.0f;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens = parse_csv_ints(argv[++i]);
        else if (a == "--chunks" && i + 1 < argc) chunks = parse_csv_ints(argv[++i]);
        else if (a == "--stop-layers" && i + 1 < argc) stop_layers = std::atoi(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--cache-max-gb" && i + 1 < argc) cache_max_gb = std::atof(argv[++i]);
        else if (a == "--ram-cache-mb" && i + 1 < argc) ram_cache_mb = std::atoll(argv[++i]);
        else if (a == "--prefill-chunk" && i + 1 < argc) gp_overrides.prefill_chunk = std::atoi(argv[++i]);
        else if (a == "--gen-tokens" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--mtp-depth" && i + 1 < argc) mtp_depth = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) gp_overrides.temperature = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--top-p" && i + 1 < argc) gp_overrides.top_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--top-k" && i + 1 < argc) gp_overrides.top_k = std::atoi(argv[++i]);
        else if (a == "--min-p" && i + 1 < argc) gp_overrides.min_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--repetition-penalty" && i + 1 < argc) gp_overrides.repetition_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--presence-penalty" && i + 1 < argc) gp_overrides.presence_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--frequency-penalty" && i + 1 < argc) gp_overrides.frequency_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) gp_overrides.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--kv-f32") kv_dtype = q4::KvCacheDType::F32;
        else if (a == "--kv-q8") kv_dtype = q4::KvCacheDType::Q8;
        else if (a == "--gdn-bf16") gdn_bf16 = true;
        else if (a == "--ple-ram") ple_ssd = false;
        else if (a == "--ple-ssd") ple_ssd = true;
        else if (a == "--moe-ssd") moe_ssd_layers = 10000;
        else if (a == "--moe-ram") moe_ssd_layers = 0;
        else if (a == "--moe-ssd-layers" && i + 1 < argc) moe_ssd_layers = std::atoi(argv[++i]);
        else if (a == "--moe-cache-mb" && i + 1 < argc) moe_cache_mb = static_cast<size_t>(std::atoll(argv[++i]));
        else if (a == "--cmd-layers" && i + 1 < argc) cmd_layers = std::atoi(argv[++i]);
        else if (a == "--repeat-gen" && i + 1 < argc) repeat_gen = std::max(1, std::atoi(argv[++i]));
        else if (a == "--abort-after-calls" && i + 1 < argc) abort_after_calls = std::atoi(argv[++i]);
        else if (a == "--mtp") use_mtp = true;
        else if (a == "--no-mtp") use_mtp = false;
        else if (a == "--dump-config") dump_config = true;
    }

    if (dump_config) {
        q4::Qwen4Config cfg = q4::Qwen4Config::load_from_dir(model_dir);
        q4::Json j = q4::Json::object();
        j["num_hidden_layers"] = cfg.num_hidden_layers;
        j["num_experts"] = cfg.num_experts;
        j["num_experts_per_tok"] = cfg.num_experts_per_tok;
        j["rope_theta"] = static_cast<double>(cfg.rope_theta);
        j["mtp_num_hidden_layers"] = cfg.mtp_num_hidden_layers;
        j["mtp_num_experts"] = cfg.mtp_num_experts;
        j["mtp_num_experts_per_tok"] = cfg.mtp_num_experts_per_tok;
        j["mtp_rope_theta"] = static_cast<double>(cfg.mtp_rope_theta);
        std::printf("%s\n", j.dump().c_str());
        return 0;
    }

    q4::MetalRuntime rt;
    q4::Qwen4Model model(rt);
    q4::ModelLoadOptions opts;
    opts.kv_dtype = kv_dtype;
    opts.gdn_bf16 = gdn_bf16;
    opts.ple_ssd_offload = ple_ssd;
    opts.max_seq_len = 2048;
    opts.max_chunk_tokens = 128;
    opts.moe_ssd_layers = moe_ssd_layers;
    opts.moe_cache_mb = moe_cache_mb;
    opts.cmd_layers = cmd_layers;
    model.load(model_dir, opts);

    if (gen_tokens > 0) {
        q4::BpeTokenizer tok;
        tok.load_from_dir(model_dir);
        uint64_t ram_bytes = (ram_cache_mb > 0) ? (static_cast<uint64_t>(ram_cache_mb) << 20) : 0ULL;
        q4::PrefixSsdCache pcache(cache_dir, gb_to_bytes(cache_max_gb), ram_bytes);
        q4::InferenceEngine eng(model, tok, pcache.enabled() ? &pcache : nullptr);
        q4::GenerateParams gp = gp_overrides;
        gp.max_tokens = gen_tokens;
        gp.use_mtp = use_mtp;
        gp.mtp_depth = mtp_depth;
        gp.adaptive_mtp = false;
        gp.use_prefix_cache = pcache.enabled();

        std::vector<std::string> stream_chunks;
        q4::GenerateResult res;
        int abort_checks = 0;
        if (abort_after_calls >= 0) {
            gp.should_abort = [&]() {
                return (abort_checks++ >= abort_after_calls);
            };
        }
        for (int r = 0; r < repeat_gen; ++r) {
            stream_chunks.clear();
            abort_checks = 0;
            res = eng.generate_tokens(tokens, gp, [&](int32_t, const std::string& piece) {
                stream_chunks.push_back(piece);
                return true;
            });
        }

        auto to_hex = [](const std::string& s) {
            static const char kHex[] = "0123456789abcdef";
            std::string h;
            h.reserve(s.size() * 2);
            for (unsigned char c : s) {
                h.push_back(kHex[c >> 4]);
                h.push_back(kHex[c & 0xF]);
            }
            return h;
        };

        q4::Json j = q4::Json::object();
        q4::Json arr = q4::Json::array();
        for (int32_t t : res.tokens) arr.as_array_mut().push_back(t);
        q4::Json chunks_hex = q4::Json::array();
        for (const auto& c : stream_chunks) chunks_hex.as_array_mut().push_back(to_hex(c));
        j["tokens"] = std::move(arr);
        j["text_hex"] = to_hex(res.text);
        j["stream_chunks_hex"] = std::move(chunks_hex);
        j["mtp_cycles"] = res.metrics.mtp_cycles;
        j["mtp_drafted"] = res.metrics.mtp_drafted;
        j["mtp_accepted"] = res.metrics.mtp_accepted;
        j["cached_prefix_tokens"] = res.metrics.cached_prefix_tokens;
        j["finish_reason"] = res.finish_reason;
        j["state_reused"] = res.metrics.state_reused;
        j["state_alloc_count"] = static_cast<int64_t>(eng.state_alloc_count());
        j["ple_ssd_reads"] = static_cast<int64_t>(res.metrics.ple_stats.ssd_reads);
        j["ple_cache_hits"] = static_cast<int64_t>(res.metrics.ple_stats.cache_hits);
        j["moe_ssd_layers"] = model.moe_ssd_layers_count();
        j["moe_ssd_reads"] = static_cast<int64_t>(res.metrics.moe_ssd_stats.ssd_reads);
        j["moe_cache_hits"] = static_cast<int64_t>(res.metrics.moe_ssd_stats.cache_hits);
        std::printf("%s\n", j.dump().c_str());
        return 0;
    }

    if (chunks.empty()) chunks.push_back(static_cast<int32_t>(tokens.size()));
    q4::SequenceState st = model.create_state(512);
    size_t pos = 0;
    const auto& cfg = model.config();

    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        int sz = chunks[ci];
        auto res = model.forward(tokens.data() + pos, sz, st,
                                 /*compute_all_logits=*/true,
                                 /*capture_verify_snapshots=*/false,
                                 /*compute_gpu_argmax=*/false,
                                 stop_layers);
        pos += static_cast<size_t>(sz);

        if (!out_dir.empty()) {
            std::string pfx = out_dir + "/c" + std::to_string(ci) + "_";
            size_t h_bytes = static_cast<size_t>(sz) * cfg.hc_count * cfg.hidden_size * sizeof(float);
            write_bin(pfx + "h.bin", res.pre_mixer_H, h_bytes);
            if (res.logits && res.logits_rows > 0) {
                write_bin(pfx + "logits.bin", res.logits,
                          static_cast<size_t>(res.logits_rows) * cfg.vocab_size * sizeof(float));
            }

            // Dump GDN / PLE / QSA states for exact contract verification!
            size_t g_i = 0, q_i = 0, p_i = 0;
            int n_layers = (stop_layers > 0) ? stop_layers : cfg.num_hidden_layers;
            for (int l = 0; l < n_layers; ++l) {
                if (cfg.is_linear_layer[l]) {
                    write_bin(pfx + "L" + std::to_string(l) + "_conv.bin",
                              st.gdn[g_i].conv_state.contents(), st.gdn[g_i].conv_state.nbytes());
                    write_bin(pfx + "L" + std::to_string(l) + "_ssm.bin",
                              st.gdn[g_i].ssm_state.contents(), st.gdn[g_i].ssm_state.nbytes());
                    ++g_i;
                } else {
                    const auto& qs = st.qsa[q_i];
                    size_t elem = (kv_dtype == q4::KvCacheDType::Q8) ? 1 : (kv_dtype == q4::KvCacheDType::BF16 ? 2 : 4);
                    size_t ik_elem = (kv_dtype == q4::KvCacheDType::F32) ? 4 : 2;
                    // Write contiguous [Hkv, seq_len, head_dim]
                    std::vector<uint8_t> k_out(static_cast<size_t>(cfg.num_key_value_heads) * qs.seq_len * cfg.head_dim * elem);
                    std::vector<uint8_t> v_out(k_out.size());
                    for (int h = 0; h < cfg.num_key_value_heads; ++h) {
                        size_t src_off = static_cast<size_t>(h) * qs.max_seq * cfg.head_dim * elem;
                        size_t dst_off = static_cast<size_t>(h) * qs.seq_len * cfg.head_dim * elem;
                        size_t row_bytes = static_cast<size_t>(qs.seq_len) * cfg.head_dim * elem;
                        std::memcpy(k_out.data() + dst_off, static_cast<const uint8_t*>(qs.k_cache.contents()) + src_off, row_bytes);
                        std::memcpy(v_out.data() + dst_off, static_cast<const uint8_t*>(qs.v_cache.contents()) + src_off, row_bytes);
                    }
                    write_bin(pfx + "L" + std::to_string(l) + "_k.bin", k_out.data(), k_out.size());
                    write_bin(pfx + "L" + std::to_string(l) + "_v.bin", v_out.data(), v_out.size());
                    write_bin(pfx + "L" + std::to_string(l) + "_ik.bin", qs.ik_raw_cache.contents(),
                              static_cast<size_t>(qs.seq_len) * cfg.indexer_head_dim * ik_elem);
                    write_bin(pfx + "L" + std::to_string(l) + "_ip.bin", qs.ipos_cache.contents(),
                              static_cast<size_t>(qs.seq_len) * sizeof(int32_t));
                    ++q_i;
                }
                if (cfg.ple_index_for_layer(l) >= 0) {
                    write_bin(pfx + "L" + std::to_string(l) + "_ple_conv.bin",
                              st.ple[p_i].conv_state.contents(), st.ple[p_i].conv_state.nbytes());
                    write_bin(pfx + "L" + std::to_string(l) + "_ple_hist.bin",
                              st.ple[p_i].history.data(), st.ple[p_i].history.size() * sizeof(int64_t));
                    ++p_i;
                }
            }
        }
    }
    return 0;
}

int cmd_run_or_serve(bool serve_mode, int argc, char** argv) {
    std::string model_dir, prompt, cache_dir, host = "127.0.0.1";
    int port = 8080;
    double cache_max_gb = 16.0;
    int64_t ram_cache_mb = -1; // -1: auto (2048 MB in serve on >=24GB GPU working set, 512 MB on 16GB, 0 in one-shot)
    q4::ModelLoadOptions lopts;
    q4::GenerateParams gparams;
    bool enable_thinking = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--cache-max-gb" && i + 1 < argc) cache_max_gb = std::atof(argv[++i]);
        else if (a == "--ram-cache-mb" && i + 1 < argc) ram_cache_mb = std::atoll(argv[++i]);
        else if (a == "--prefill-chunk" && i + 1 < argc) gparams.prefill_chunk = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) gparams.max_tokens = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) gparams.temperature = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--top-p" && i + 1 < argc) gparams.top_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--top-k" && i + 1 < argc) gparams.top_k = std::atoi(argv[++i]);
        else if (a == "--min-p" && i + 1 < argc) gparams.min_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--repetition-penalty" && i + 1 < argc) gparams.repetition_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--presence-penalty" && i + 1 < argc) gparams.presence_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--frequency-penalty" && i + 1 < argc) gparams.frequency_penalty = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) gparams.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--mtp-depth" && i + 1 < argc) gparams.mtp_depth = std::atoi(argv[++i]);
        else if (a == "--ple-cache-mb" && i + 1 < argc) lopts.ple_cache_mb = static_cast<size_t>(std::atoll(argv[++i]));
        else if (a == "--max-seq" && i + 1 < argc) lopts.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--kv-q8") lopts.kv_dtype = q4::KvCacheDType::Q8;
        else if (a == "--kv-f32") lopts.kv_dtype = q4::KvCacheDType::F32;
        else if (a == "--gdn-bf16") lopts.gdn_bf16 = true;
        else if (a == "--mtp") { gparams.use_mtp = true; lopts.load_mtp = true; }
        else if (a == "--no-mtp") { gparams.use_mtp = false; lopts.load_mtp = false; }
        else if (a == "--ple-ssd") lopts.ple_ssd_offload = true;
        else if (a == "--ple-ram") lopts.ple_ssd_offload = false;
        else if (a == "--moe-ssd") lopts.moe_ssd_layers = 10000;
        else if (a == "--moe-ram") lopts.moe_ssd_layers = 0;
        else if (a == "--moe-ssd-layers" && i + 1 < argc) lopts.moe_ssd_layers = std::atoi(argv[++i]);
        else if (a == "--moe-cache-mb" && i + 1 < argc) lopts.moe_cache_mb = static_cast<size_t>(std::atoll(argv[++i]));
        else if (a == "--ram-budget-gb" && i + 1 < argc) lopts.ram_budget_gb = std::atof(argv[++i]);
        else if (a == "--cmd-layers" && i + 1 < argc) lopts.cmd_layers = std::atoi(argv[++i]);
        else if (a == "--thinking") enable_thinking = true;
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required.\n");
        print_usage();
        return 1;
    }

    auto t0 = Clock::now();
    q4::MetalRuntime rt;
    q4::Qwen4Model model(rt);
    model.load(model_dir, lopts);
    q4::BpeTokenizer tok;
    if (!tok.load_from_dir(model_dir)) {
        std::fprintf(stderr, "Warning: tokenizer.json not found in %s\n", model_dir.c_str());
    }
    double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const char* kv_str = (lopts.kv_dtype == q4::KvCacheDType::Q8) ? "Q8"
                         : (lopts.kv_dtype == q4::KvCacheDType::BF16 ? "BF16" : "F32");
    std::fprintf(stderr, "Loaded Qwen4 model on %s in %.1f ms | resident=%.2f GB | MTP=%s | PLE=%s | MoE-SSD=%d/%dL | CmdChunk=%d | KV=%s | GDN=%s\n",
                 rt.device_name().c_str(), load_ms,
                 static_cast<double>(model.resident_weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 model.has_mtp() ? "ON" : "OFF",
                 lopts.ple_ssd_offload ? "SSD-offload" : "RAM",
                 model.moe_ssd_layers_count(), model.config().num_hidden_layers,
                 model.cmd_layers(),
                 kv_str,
                 lopts.gdn_bf16 ? "BF16" : "FP32");

    if (ram_cache_mb < 0) {
        if (serve_mode || prompt.empty()) {
            ram_cache_mb = (rt.recommended_working_set_bytes() >= (24ULL << 30)) ? 2048 : 512;
        } else {
            ram_cache_mb = 0;
        }
    }
    uint64_t ram_cache_bytes = (ram_cache_mb > 0) ? (static_cast<uint64_t>(ram_cache_mb) << 20) : 0ULL;
    q4::PrefixSsdCache pcache(cache_dir, gb_to_bytes(cache_max_gb), ram_cache_bytes);
    q4::InferenceEngine engine(model, tok, pcache.enabled() ? &pcache : nullptr);

    if (serve_mode) {
        q4::ServerConfig scfg;
        scfg.host = host;
        scfg.port = port;
        scfg.default_mtp = gparams.use_mtp;
        scfg.default_mtp_depth = gparams.mtp_depth;
        scfg.default_enable_thinking = enable_thinking;
        q4::HttpServer server(engine, scfg);
        g_server = &server;
        std::signal(SIGINT, handle_sigint);
        std::signal(SIGTERM, handle_sigint);
        server.run();
        g_server = nullptr;
        return 0;
    }

    auto run_one = [&](const std::string& user_text) {
        std::vector<q4::ChatMessage> msgs = {{"user", user_text}};
        auto res = engine.generate_chat(msgs, gparams, enable_thinking,
                                        [](int32_t, const std::string& piece) {
                                            std::fwrite(piece.data(), 1, piece.size(), stdout);
                                            std::fflush(stdout);
                                            return true;
                                        });
        std::printf("\n\n[prompt=%d cached=%d gen=%d | TTFT=%.1fms prefill=%.1f tok/s | decode=%.2f tok/s",
                    res.metrics.prompt_tokens, res.metrics.cached_prefix_tokens,
                    res.metrics.generated_tokens, res.metrics.ttft_ms,
                    res.metrics.prefill_tok_s, res.metrics.decode_tok_s);
        if (res.metrics.mtp_cycles > 0) {
            std::printf(" | MTP accept=%.1f%% (%.2f tok/step)",
                        res.metrics.mtp_accept_rate * 100.0, res.metrics.mtp_tokens_per_step);
        }
        if (res.metrics.ple_stats.lookups > 0) {
            std::printf(" | PLE hits=%llu/%llu ssd=%llu",
                        static_cast<unsigned long long>(res.metrics.ple_stats.cache_hits),
                        static_cast<unsigned long long>(res.metrics.ple_stats.lookups),
                        static_cast<unsigned long long>(res.metrics.ple_stats.ssd_reads));
        }
        if (res.metrics.moe_ssd_stats.lookups > 0) {
            std::printf(" | MoE-SSD hits=%llu/%llu ssd=%llu (%.1f MB)",
                        static_cast<unsigned long long>(res.metrics.moe_ssd_stats.cache_hits),
                        static_cast<unsigned long long>(res.metrics.moe_ssd_stats.lookups),
                        static_cast<unsigned long long>(res.metrics.moe_ssd_stats.ssd_reads),
                        static_cast<double>(res.metrics.moe_ssd_stats.ssd_bytes) / (1024.0 * 1024.0));
        }
        std::printf("]\n");
    };

    if (!prompt.empty()) {
        run_one(prompt);
        return 0;
    }

    std::string line;
    std::fprintf(stderr, "Interactive mode (Ctrl-D to quit):\n");
    while (true) {
        std::fprintf(stderr, "\n> ");
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        run_one(line);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    try {
        std::string cmd = argv[1];
        if (cmd == "bench") return cmd_bench(argc, argv);
        if (cmd == "verify-fixture") return cmd_verify_fixture(argc, argv);
        if (cmd == "run") return cmd_run_or_serve(false, argc, argv);
        if (cmd == "serve") return cmd_run_or_serve(true, argc, argv);
        print_usage();
        return 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal error: %s\n", ex.what());
        return 1;
    }
}
