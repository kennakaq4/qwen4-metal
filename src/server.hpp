#pragma once

#include "engine.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>

namespace q4 {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "qwen4-35b-a3b";
    bool default_mtp = true;
    int default_mtp_depth = 3;
    bool default_enable_thinking = false;
};

class HttpServer {
public:
    HttpServer(InferenceEngine& engine, const ServerConfig& cfg);
    ~HttpServer();

    // Blocking serve loop (handles SIGINT cleanly via stop()).
    void run();
    void stop();

private:
    InferenceEngine& engine_;
    ServerConfig cfg_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> req_seq_{0};
    std::mutex engine_mu_;
    std::mutex workers_mu_;
    std::condition_variable workers_cv_;
    int active_workers_ = 0;

    void handle_client(int client_fd);
    void handle_openai_chat(int client_fd, const std::string& body);
    void handle_anthropic_messages(int client_fd, const std::string& body);
    void handle_anthropic_count_tokens(int client_fd, const std::string& body);
};

} // namespace q4
