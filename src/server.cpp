#include "server.hpp"
#include "json.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <netinet/in.h>
#include <poll.h>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

namespace q4 {

namespace {

constexpr size_t kMaxHttpBody = 16 * 1024 * 1024;

constexpr const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Non-blocking socket check for immediate Esc / client disconnect cancellation during prefill & decode.
bool is_client_disconnected(int fd) {
    if (fd < 0) return true;
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLHUP | POLLERR;
    int r = ::poll(&pfd, 1, 0);
    if (r <= 0) return false;
    if (pfd.revents & (POLLERR | POLLNVAL)) return true;
    if (pfd.revents & (POLLHUP | POLLIN)) {
        char c = 0;
        ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true; // TCP FIN / EOF from client disconnect
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

void send_cors_preflight(int fd) {
    std::string hdr = std::string("HTTP/1.1 204 No Content\r\n") +
                      kCorsHeaders +
                      "Content-Length: 0\r\n"
                      "Connection: close\r\n\r\n";
    send_str(fd, hdr);
}

void send_json_response(int fd, int status, const char* status_text, const Json& body) {
    std::string payload = body.dump();
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n" +
                      kCorsHeaders +
                      "Content-Type: application/json\r\n"
                      "Content-Length: " + std::to_string(payload.size()) + "\r\n"
                      "Connection: close\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, payload);
}

bool send_sse_headers(int fd) {
    std::string hdr = std::string("HTTP/1.1 200 OK\r\n") +
                      kCorsHeaders +
                      "Content-Type: text/event-stream\r\n"
                      "Cache-Control: no-cache\r\n"
                      "Connection: close\r\n\r\n";
    return send_str(fd, hdr);
}

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

bool is_all_ws(std::string_view s) {
    for (unsigned char c : s) {
        if (!std::isspace(c)) return false;
    }
    return true;
}

std::string format_tool_call_xml(const std::string& name, const Json& args) {
    Json call = Json::object();
    call["name"] = name;
    call["arguments"] = args;
    return "<tool_call>\n" + call.dump() + "\n</tool_call>";
}

std::string extract_content_text(const Json& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content.as_array()) {
            if (!part.is_object()) continue;
            const std::string& ptype = part.at("type").as_string();
            if (ptype == "text") {
                out += part.at("text").as_string();
            } else if (ptype == "tool_use") {
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
                const Json& inp = part.contains("input") ? part.at("input") : Json::object();
                out += format_tool_call_xml(part.at("name").as_string(), inp);
            } else if (ptype == "tool_result") {
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
                std::string body = extract_content_text(part.at("content"));
                out += "<tool_response>\n" + body + "\n</tool_response>";
            }
        }
        return out;
    }
    return "";
}

std::string build_openai_tools_prompt(const Json& tools) {
    if (!tools.is_array() || tools.size() == 0) return "";
    std::vector<std::string> lines;
    lines.reserve(tools.size());
    for (const auto& t : tools.as_array()) {
        if (!t.is_object()) continue;
        if (t.contains("function") && t.at("function").is_object()) {
            const Json& fn = t.at("function");
            Json spec = Json::object();
            spec["type"] = "function";
            Json fobj = Json::object();
            fobj["name"] = fn.at("name").as_string();
            if (fn.contains("description") && fn.at("description").is_string()) {
                fobj["description"] = fn.at("description").as_string();
            }
            if (fn.contains("parameters")) {
                fobj["parameters"] = fn.at("parameters");
            }
            spec["function"] = std::move(fobj);
            lines.push_back(spec.dump());
        } else if (t.contains("name") && t.at("name").is_string()) {
            Json spec = Json::object();
            spec["type"] = "function";
            Json fobj = Json::object();
            fobj["name"] = t.at("name").as_string();
            if (t.contains("description") && t.at("description").is_string()) {
                fobj["description"] = t.at("description").as_string();
            }
            if (t.contains("parameters")) {
                fobj["parameters"] = t.at("parameters");
            }
            spec["function"] = std::move(fobj);
            lines.push_back(spec.dump());
        }
    }
    return BpeTokenizer::format_tools_prompt(lines);
}

std::string build_anthropic_tools_prompt(const Json& tools) {
    if (!tools.is_array() || tools.size() == 0) return "";
    std::vector<std::string> lines;
    lines.reserve(tools.size());
    for (const auto& t : tools.as_array()) {
        if (!t.is_object() || !t.contains("name")) continue;
        Json spec = Json::object();
        spec["type"] = "function";
        Json fobj = Json::object();
        fobj["name"] = t.at("name").as_string();
        if (t.contains("description") && t.at("description").is_string()) {
            fobj["description"] = t.at("description").as_string();
        }
        if (t.contains("input_schema")) {
            fobj["parameters"] = t.at("input_schema");
        } else if (t.contains("parameters")) {
            fobj["parameters"] = t.at("parameters");
        }
        spec["function"] = std::move(fobj);
        lines.push_back(spec.dump());
    }
    return BpeTokenizer::format_tools_prompt(lines);
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
    Json arguments_obj;
};

size_t partial_suffix_match(std::string_view text, std::string_view tag) {
    size_t max_k = std::min(text.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (text.substr(text.size() - k) == tag.substr(0, k)) {
            return k;
        }
    }
    return 0;
}

bool try_parse_tool_call(const std::string& raw, const std::string& id_prefix,
                         size_t call_idx, ParsedToolCall& out) {
    std::string trimmed = trim_ws(raw);
    if (trimmed.empty()) return false;
    try {
        Json j = Json::parse(trimmed);
        if (!j.is_object() || !j.contains("name") || !j.at("name").is_string()) return false;
        out.id = id_prefix + std::to_string(call_idx);
        out.name = j.at("name").as_string();
        if (!j.contains("arguments") || j.at("arguments").is_null()) {
            out.arguments_obj = Json::object();
            out.arguments_json = "{}";
        } else if (j.at("arguments").is_string()) {
            out.arguments_json = j.at("arguments").as_string();
            try {
                Json parsed = Json::parse(out.arguments_json);
                out.arguments_obj = parsed.is_object() ? std::move(parsed) : Json::object();
            } catch (...) {
                out.arguments_obj = Json::object();
            }
        } else {
            out.arguments_obj = j.at("arguments");
            out.arguments_json = out.arguments_obj.dump();
        }
        return true;
    } catch (...) {
        return false;
    }
}

// Incremental streaming/non-streaming parser for <think>...</think> and <tool_call>...</tool_call>.
class OutputTagParser {
public:
    static constexpr std::string_view kThinkOpen = "<think>";
    static constexpr std::string_view kThinkClose = "</think>";
    static constexpr std::string_view kToolOpen = "<tool_call>";
    static constexpr std::string_view kToolClose = "</tool_call>";

    OutputTagParser(bool parse_thinking,
                    bool parse_tools,
                    std::string tool_id_prefix,
                    std::function<void(const std::string&)> on_text,
                    std::function<void(const std::string&)> on_thinking,
                    std::function<void(const ParsedToolCall&)> on_tool_call)
        : parse_thinking_(parse_thinking),
          parse_tools_(parse_tools),
          tool_id_prefix_(std::move(tool_id_prefix)),
          on_text_(std::move(on_text)),
          on_thinking_(std::move(on_thinking)),
          on_tool_call_(std::move(on_tool_call)) {}

    void feed(const std::string& piece) {
        if (piece.empty()) return;
        if (!parse_thinking_ && !parse_tools_) {
            if (on_text_) on_text_(piece);
            return;
        }
        buf_ += piece;
        drain();
    }

    void finish() {
        if (!parse_thinking_ && !parse_tools_) return;
        if (state_ == State::Normal) {
            if (!buf_.empty() && on_text_) on_text_(buf_);
            buf_.clear();
        } else if (state_ == State::InThink) {
            if (!buf_.empty() && on_thinking_) on_thinking_(buf_);
            buf_.clear();
        } else if (state_ == State::InToolCall) {
            tool_buf_ += buf_;
            buf_.clear();
            ParsedToolCall tc;
            if (try_parse_tool_call(tool_buf_, tool_id_prefix_, tool_count_, tc)) {
                ++tool_count_;
                if (on_tool_call_) on_tool_call_(tc);
            } else if (!tool_buf_.empty() && on_text_) {
                on_text_(std::string(kToolOpen) + tool_buf_);
            }
            tool_buf_.clear();
        }
    }

    size_t tool_call_count() const { return tool_count_; }

private:
    enum class State { Normal, InThink, InToolCall };

    bool parse_thinking_ = false;
    bool parse_tools_ = false;
    std::string tool_id_prefix_;
    std::function<void(const std::string&)> on_text_;
    std::function<void(const std::string&)> on_thinking_;
    std::function<void(const ParsedToolCall&)> on_tool_call_;
    State state_ = State::Normal;
    std::string buf_;
    std::string tool_buf_;
    size_t tool_count_ = 0;

    void drain() {
        while (!buf_.empty()) {
            if (state_ == State::Normal) {
                size_t p_think = parse_thinking_ ? buf_.find(kThinkOpen) : std::string::npos;
                size_t p_tool = parse_tools_ ? buf_.find(kToolOpen) : std::string::npos;
                if (p_think != std::string::npos && (p_tool == std::string::npos || p_think <= p_tool)) {
                    if (p_think > 0 && on_text_) on_text_(buf_.substr(0, p_think));
                    buf_.erase(0, p_think + kThinkOpen.size());
                    state_ = State::InThink;
                    continue;
                }
                if (p_tool != std::string::npos) {
                    if (p_tool > 0 && on_text_) on_text_(buf_.substr(0, p_tool));
                    buf_.erase(0, p_tool + kToolOpen.size());
                    tool_buf_.clear();
                    state_ = State::InToolCall;
                    continue;
                }
                size_t keep = 0;
                if (parse_thinking_) keep = std::max(keep, partial_suffix_match(buf_, kThinkOpen));
                if (parse_tools_) keep = std::max(keep, partial_suffix_match(buf_, kToolOpen));
                size_t emit_n = buf_.size() - keep;
                if (emit_n > 0) {
                    if (on_text_) on_text_(buf_.substr(0, emit_n));
                    buf_.erase(0, emit_n);
                }
                break;
            } else if (state_ == State::InThink) {
                size_t pos = buf_.find(kThinkClose);
                if (pos != std::string::npos) {
                    if (pos > 0 && on_thinking_) on_thinking_(buf_.substr(0, pos));
                    buf_.erase(0, pos + kThinkClose.size());
                    state_ = State::Normal;
                    continue;
                }
                size_t keep = partial_suffix_match(buf_, kThinkClose);
                size_t emit_n = buf_.size() - keep;
                if (emit_n > 0) {
                    if (on_thinking_) on_thinking_(buf_.substr(0, emit_n));
                    buf_.erase(0, emit_n);
                }
                break;
            } else { // State::InToolCall
                size_t pos = buf_.find(kToolClose);
                if (pos != std::string::npos) {
                    tool_buf_.append(buf_, 0, pos);
                    buf_.erase(0, pos + kToolClose.size());
                    ParsedToolCall tc;
                    if (try_parse_tool_call(tool_buf_, tool_id_prefix_, tool_count_, tc)) {
                        ++tool_count_;
                        if (on_tool_call_) on_tool_call_(tc);
                    } else if (on_text_) {
                        on_text_(std::string(kToolOpen) + tool_buf_ + std::string(kToolClose));
                    }
                    tool_buf_.clear();
                    state_ = State::Normal;
                    continue;
                }
                size_t keep = partial_suffix_match(buf_, kToolClose);
                size_t emit_n = buf_.size() - keep;
                if (emit_n > 0) {
                    tool_buf_.append(buf_, 0, emit_n);
                    buf_.erase(0, emit_n);
                }
                break;
            }
        }
    }
};

void parse_common_sampling(const Json& req, const ServerConfig& cfg, GenerateParams& gp) {
    gp.temperature = static_cast<float>(req.at("temperature").as_double(0.0));
    gp.top_p = static_cast<float>(req.at("top_p").as_double(0.95));
    gp.top_k = static_cast<int>(req.at("top_k").as_int(40));
    gp.min_p = static_cast<float>(req.at("min_p").as_double(0.0));
    gp.repetition_penalty = static_cast<float>(req.at("repetition_penalty").as_double(1.0));
    gp.presence_penalty = static_cast<float>(req.at("presence_penalty").as_double(0.0));
    gp.frequency_penalty = static_cast<float>(req.at("frequency_penalty").as_double(0.0));
    if (req.contains("seed") && req.at("seed").is_number()) {
        gp.seed = static_cast<uint64_t>(req.at("seed").as_int(42));
    }
    gp.use_mtp = cfg.default_mtp;
    gp.mtp_depth = cfg.default_mtp_depth;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 65536 && hdr_end == std::string::npos) return false;
    }

    std::string header_part = buf.substr(0, hdr_end);
    size_t line_end = header_part.find("\r\n");
    std::string req_line = header_part.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_len = 0;
    bool is_chunked = false;
    size_t pos = (line_end == std::string::npos) ? header_part.size() : line_end + 2;
    while (pos < header_part.size()) {
        size_t next = header_part.find("\r\n", pos);
        std::string line = header_part.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = line.substr(0, colon);
            for (char& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (k == "content-length") {
                content_len = static_cast<size_t>(std::strtoull(line.c_str() + colon + 1, nullptr, 10));
            } else if (k == "transfer-encoding") {
                std::string v = line.substr(colon + 1);
                for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (v.find("chunked") != std::string::npos) is_chunked = true;
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    if (is_chunked) {
        std::string raw = buf.substr(hdr_end + 4);
        size_t rpos = 0;
        req.body.clear();

        auto ensure_bytes = [&](size_t need) -> bool {
            while (raw.size() - rpos < need) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, static_cast<size_t>(n));
                if ((raw.size() - rpos) + req.body.size() > kMaxHttpBody + 65536) return false;
            }
            return true;
        };
        auto read_crlf_line = [&](std::string& out_line) -> bool {
            while (true) {
                size_t crlf = raw.find("\r\n", rpos);
                if (crlf != std::string::npos) {
                    out_line = raw.substr(rpos, crlf - rpos);
                    rpos = crlf + 2;
                    return true;
                }
                if (raw.size() - rpos > 8192) return false;
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, static_cast<size_t>(n));
            }
        };

        while (true) {
            std::string size_line;
            if (!read_crlf_line(size_line)) return false;
            size_t semi = size_line.find(';');
            if (semi != std::string::npos) size_line.resize(semi);
            size_line = trim_ws(size_line);
            if (size_line.empty()) return false;
            char* endp = nullptr;
            unsigned long long chunk_sz = std::strtoull(size_line.c_str(), &endp, 16);
            if (endp != size_line.c_str() + size_line.size()) return false;
            if (chunk_sz == 0) {
                // Consume optional trailers until empty CRLF line.
                std::string trailer;
                while (read_crlf_line(trailer) && !trailer.empty()) {}
                break;
            }
            if (chunk_sz > kMaxHttpBody || req.body.size() + chunk_sz > kMaxHttpBody) return false;
            size_t csz = static_cast<size_t>(chunk_sz);
            if (!ensure_bytes(csz + 2)) return false;
            if (raw[rpos + csz] != '\r' || raw[rpos + csz + 1] != '\n') return false;
            req.body.append(raw, rpos, csz);
            rpos += csz + 2;
            if (rpos > 65536) {
                raw.erase(0, rpos);
                rpos = 0;
            }
        }
        return true;
    }

    if (content_len > kMaxHttpBody) return false;

    req.body = buf.substr(hdr_end + 4);
    while (req.body.size() < content_len) {
        size_t remain = content_len - req.body.size();
        ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), remain), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

void parse_anthropic_prompt_inputs(const Json& req,
                                   const ServerConfig& cfg,
                                   std::vector<ChatMessage>& msgs,
                                   std::string& tools_prompt,
                                   bool& enable_thinking) {
    msgs.clear();
    if (req.contains("system")) {
        std::string sys = extract_content_text(req.at("system"));
        if (!sys.empty()) msgs.push_back(ChatMessage{"system", sys});
    }
    if (req.contains("messages") && req.at("messages").is_array()) {
        for (const auto& m : req.at("messages").as_array()) {
            msgs.push_back(ChatMessage{m.at("role").as_string(), extract_content_text(m.at("content"))});
        }
    }
    enable_thinking = cfg.default_enable_thinking;
    if (req.contains("enable_thinking") && req.at("enable_thinking").is_bool()) {
        enable_thinking = req.at("enable_thinking").as_bool();
    }
    if (req.contains("thinking") && req.at("thinking").is_object()) {
        const std::string& ttype = req.at("thinking").at("type").as_string();
        enable_thinking = (ttype == "enabled" || ttype == "adaptive");
    }
    tools_prompt.clear();
    if (req.contains("tools")) {
        tools_prompt = build_anthropic_tools_prompt(req.at("tools"));
    }
}

void send_anthropic_error(int fd, int status, const char* status_text,
                          const char* err_type, const std::string& message) {
    Json inner = Json::object();
    inner["type"] = err_type;
    inner["message"] = message;
    Json err = Json::object();
    err["type"] = "error";
    err["error"] = std::move(inner);
    send_json_response(fd, status, status_text, err);
}

} // namespace

HttpServer::HttpServer(InferenceEngine& engine, const ServerConfig& cfg)
    : engine_(engine), cfg_(cfg) {}

HttpServer::~HttpServer() {
    stop();
    std::unique_lock<std::mutex> lk(workers_mu_);
    workers_cv_.wait(lk, [&]() { return active_workers_ == 0; });
}

void HttpServer::stop() {
    running_.store(false);
}

void HttpServer::run() {
    ::signal(SIGPIPE, SIG_IGN);
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) throw std::runtime_error("socket() failed");

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("Invalid bind host: " + cfg_.host);
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        int e = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("bind() failed on " + cfg_.host + ":" +
                                 std::to_string(cfg_.port) + " (" + std::strerror(e) + ")");
    }
    if (::listen(listen_fd_, 32) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed");
    }

    running_.store(true);
    std::fprintf(stderr, "q4engine server listening on http://%s:%d (OpenAI + Anthropic API)\n",
                 cfg_.host.c_str(), cfg_.port);

    while (running_.load()) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 100);
        if (pr <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;

        sockaddr_in cli{};
        socklen_t cli_len = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &cli_len);
        if (cfd < 0) {
            if (!running_.load()) break;
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(workers_mu_);
            ++active_workers_;
        }
        std::thread([this, cfd]() {
            timeval rtv{};
            rtv.tv_sec = 30;
            timeval stv{};
            stv.tv_sec = 300;
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            handle_client(cfd);
            ::close(cfd);
            {
                std::lock_guard<std::mutex> lk(workers_mu_);
                --active_workers_;
            }
            workers_cv_.notify_all();
        }).detach();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    std::unique_lock<std::mutex> lk(workers_mu_);
    workers_cv_.wait(lk, [&]() { return active_workers_ == 0; });
}

void HttpServer::handle_client(int client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd, req)) return;

    try {
        if (req.method == "OPTIONS") {
            send_cors_preflight(client_fd);
            return;
        }
        if (req.method == "GET" && req.path == "/health") {
            Json ok = Json::object();
            ok["status"] = "ok";
            ok["model"] = cfg_.model_id;
            send_json_response(client_fd, 200, "OK", ok);
            return;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            Json m = Json::object();
            m["id"] = cfg_.model_id;
            m["object"] = "model";
            m["owned_by"] = "q4engine";
            Json data = Json::array();
            data.as_array_mut().push_back(std::move(m));
            Json resp = Json::object();
            resp["object"] = "list";
            resp["data"] = std::move(data);
            send_json_response(client_fd, 200, "OK", resp);
            return;
        }
        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            handle_openai_chat(client_fd, req.body);
            return;
        }
        if (req.method == "POST" && req.path == "/v1/messages") {
            handle_anthropic_messages(client_fd, req.body);
            return;
        }
        if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
            handle_anthropic_count_tokens(client_fd, req.body);
            return;
        }
        if (req.path.rfind("/v1/messages", 0) == 0) {
            send_anthropic_error(client_fd, 404, "Not Found", "not_found_error", "Not Found");
            return;
        }
        Json err = Json::object();
        err["error"] = "Not Found";
        send_json_response(client_fd, 404, "Not Found", err);
    } catch (const std::exception& ex) {
        if (req.path.rfind("/v1/messages", 0) == 0) {
            send_anthropic_error(client_fd, 400, "Bad Request", "invalid_request_error", ex.what());
            return;
        }
        Json err = Json::object();
        err["error"] = ex.what();
        send_json_response(client_fd, 400, "Bad Request", err);
    }
}

void HttpServer::handle_openai_chat(int client_fd, const std::string& body) {
    Json req = Json::parse(body);
    std::vector<ChatMessage> msgs;
    for (const auto& m : req.at("messages").as_array()) {
        std::string role = m.at("role").as_string();
        std::string content = extract_content_text(m.at("content"));
        if (role == "tool") {
            msgs.push_back(ChatMessage{"user", "<tool_response>\n" + content + "\n</tool_response>"});
            continue;
        }
        if (role == "assistant" && m.contains("tool_calls") && m.at("tool_calls").is_array()) {
            for (const auto& tc : m.at("tool_calls").as_array()) {
                const Json& fn = tc.at("function");
                if (!fn.is_object()) continue;
                Json args = Json::object();
                if (fn.at("arguments").is_string()) {
                    try {
                        args = Json::parse(fn.at("arguments").as_string());
                    } catch (...) {
                        args = fn.at("arguments");
                    }
                } else if (!fn.at("arguments").is_null()) {
                    args = fn.at("arguments");
                }
                if (!content.empty() && content.back() != '\n') content.push_back('\n');
                content += format_tool_call_xml(fn.at("name").as_string(), args);
            }
        }
        msgs.push_back(ChatMessage{std::move(role), std::move(content)});
    }

    GenerateParams gp;
    gp.max_tokens = static_cast<int>(req.at("max_tokens").as_int(
        req.at("max_completion_tokens").as_int(512)));
    parse_common_sampling(req, cfg_, gp);
    if (req.contains("stop")) {
        if (req.at("stop").is_string()) gp.stop_strings.push_back(req.at("stop").as_string());
        else if (req.at("stop").is_array()) {
            for (const auto& s : req.at("stop").as_array()) gp.stop_strings.push_back(s.as_string());
        }
    }

    bool enable_thinking = cfg_.default_enable_thinking;
    if (req.contains("enable_thinking") && req.at("enable_thinking").is_bool()) {
        enable_thinking = req.at("enable_thinking").as_bool();
    }
    if (req.contains("chat_template_kwargs") && req.at("chat_template_kwargs").is_object()) {
        const Json& kw = req.at("chat_template_kwargs");
        if (kw.contains("enable_thinking") && kw.at("enable_thinking").is_bool()) {
            enable_thinking = kw.at("enable_thinking").as_bool();
        }
    }

    std::string tools_prompt;
    if (req.contains("tools")) {
        tools_prompt = build_openai_tools_prompt(req.at("tools"));
    }
    const bool has_tools = !tools_prompt.empty();

    bool stream = req.at("stream").as_bool(false);
    int64_t created = static_cast<int64_t>(std::time(nullptr));
    uint64_t seq = ++req_seq_;
    std::string req_id = "chatcmpl-" + std::to_string(created) + "-" + std::to_string(seq);
    std::string call_id_prefix = "call_" + std::to_string(seq) + "_";

    if (!stream) {
        gp.should_abort = [client_fd]() { return is_client_disconnected(client_fd); };
        GenerateResult res;
        {
            std::lock_guard<std::mutex> lk(engine_mu_);
            res = engine_.generate_chat(msgs, gp, enable_thinking, nullptr, tools_prompt);
        }
        if (res.finish_reason == "abort") return;

        std::string content_text;
        std::string reasoning_text;
        std::vector<ParsedToolCall> tool_calls;
        OutputTagParser parser(
            enable_thinking, has_tools, call_id_prefix,
            [&](const std::string& s) { content_text += s; },
            [&](const std::string& s) { reasoning_text += s; },
            [&](const ParsedToolCall& tc) { tool_calls.push_back(tc); });
        parser.feed(res.text);
        parser.finish();

        Json msg = Json::object();
        msg["role"] = "assistant";
        if (!tool_calls.empty() && is_all_ws(content_text)) {
            msg["content"] = nullptr;
        } else {
            msg["content"] = content_text;
        }
        if (!reasoning_text.empty()) {
            msg["reasoning_content"] = reasoning_text;
        }
        if (!tool_calls.empty()) {
            Json tcs = Json::array();
            for (const auto& tc : tool_calls) {
                Json fn = Json::object();
                fn["name"] = tc.name;
                fn["arguments"] = tc.arguments_json;
                Json item = Json::object();
                item["id"] = tc.id;
                item["type"] = "function";
                item["function"] = std::move(fn);
                tcs.as_array_mut().push_back(std::move(item));
            }
            msg["tool_calls"] = std::move(tcs);
        }

        Json choice = Json::object();
        choice["index"] = 0;
        choice["message"] = std::move(msg);
        choice["finish_reason"] = !tool_calls.empty() ? std::string("tool_calls") : res.finish_reason;
        Json choices = Json::array();
        choices.as_array_mut().push_back(std::move(choice));

        Json usage = Json::object();
        usage["prompt_tokens"] = res.metrics.prompt_tokens;
        usage["completion_tokens"] = res.metrics.generated_tokens;
        usage["total_tokens"] = res.metrics.prompt_tokens + res.metrics.generated_tokens;
        Json ptd = Json::object();
        ptd["cached_tokens"] = res.metrics.cached_prefix_tokens;
        usage["prompt_tokens_details"] = std::move(ptd);

        Json resp = Json::object();
        resp["id"] = req_id;
        resp["object"] = "chat.completion";
        resp["created"] = created;
        resp["model"] = cfg_.model_id;
        resp["choices"] = std::move(choices);
        resp["usage"] = std::move(usage);
        send_json_response(client_fd, 200, "OK", resp);
        return;
    }

    std::lock_guard<std::mutex> lk(engine_mu_);
    if (!send_sse_headers(client_fd)) return;

    bool ok = true;
    gp.should_abort = [client_fd, &ok]() {
        if (!ok || is_client_disconnected(client_fd)) {
            ok = false;
            return true;
        }
        return false;
    };
    auto emit_chunk = [&](Json delta) {
        if (!ok) return;
        Json choice = Json::object();
        choice["index"] = 0;
        choice["delta"] = std::move(delta);
        choice["finish_reason"] = nullptr;
        Json choices = Json::array();
        choices.as_array_mut().push_back(std::move(choice));
        Json chunk = Json::object();
        chunk["id"] = req_id;
        chunk["object"] = "chat.completion.chunk";
        chunk["created"] = created;
        chunk["model"] = cfg_.model_id;
        chunk["choices"] = std::move(choices);
        ok = send_str(client_fd, "data: " + chunk.dump() + "\n\n");
    };

    size_t streamed_tool_idx = 0;
    OutputTagParser parser(
        enable_thinking, has_tools, call_id_prefix,
        [&](const std::string& s) {
            Json delta = Json::object();
            delta["content"] = s;
            emit_chunk(std::move(delta));
        },
        [&](const std::string& s) {
            Json delta = Json::object();
            delta["reasoning_content"] = s;
            emit_chunk(std::move(delta));
        },
        [&](const ParsedToolCall& tc) {
            Json fn = Json::object();
            fn["name"] = tc.name;
            fn["arguments"] = tc.arguments_json;
            Json item = Json::object();
            item["index"] = static_cast<int64_t>(streamed_tool_idx++);
            item["id"] = tc.id;
            item["type"] = "function";
            item["function"] = std::move(fn);
            Json tcs = Json::array();
            tcs.as_array_mut().push_back(std::move(item));
            Json delta = Json::object();
            delta["tool_calls"] = std::move(tcs);
            emit_chunk(std::move(delta));
        });

    GenerateResult res = engine_.generate_chat(
        msgs, gp, enable_thinking,
        [&](int32_t, const std::string& piece) {
            parser.feed(piece);
            return ok;
        },
        tools_prompt);

    if (ok) {
        parser.finish();
    }
    if (ok) {
        Json choice = Json::object();
        choice["index"] = 0;
        choice["delta"] = Json::object();
        choice["finish_reason"] = (parser.tool_call_count() > 0) ? std::string("tool_calls") : res.finish_reason;
        Json choices = Json::array();
        choices.as_array_mut().push_back(std::move(choice));
        Json final_chunk = Json::object();
        final_chunk["id"] = req_id;
        final_chunk["object"] = "chat.completion.chunk";
        final_chunk["created"] = created;
        final_chunk["model"] = cfg_.model_id;
        final_chunk["choices"] = std::move(choices);
        send_str(client_fd, "data: " + final_chunk.dump() + "\n\n");
        send_str(client_fd, "data: [DONE]\n\n");
    }
}

void HttpServer::handle_anthropic_count_tokens(int client_fd, const std::string& body) {
    Json req = Json::parse(body);
    std::vector<ChatMessage> msgs;
    std::string tools_prompt;
    bool enable_thinking = false;
    parse_anthropic_prompt_inputs(req, cfg_, msgs, tools_prompt, enable_thinking);

    const auto& tok = engine_.tokenizer();
    std::string formatted = tok.format_chat(msgs, true, enable_thinking, tools_prompt);
    size_t n_toks = tok.is_loaded() ? tok.encode(formatted, true).size()
                                    : (formatted.size() + 3) / 4;

    Json resp = Json::object();
    resp["input_tokens"] = static_cast<int64_t>(n_toks);
    send_json_response(client_fd, 200, "OK", resp);
}

void HttpServer::handle_anthropic_messages(int client_fd, const std::string& body) {
    Json req = Json::parse(body);
    std::vector<ChatMessage> msgs;
    std::string tools_prompt;
    bool enable_thinking = false;
    parse_anthropic_prompt_inputs(req, cfg_, msgs, tools_prompt, enable_thinking);
    const bool has_tools = !tools_prompt.empty();

    std::string resp_model = cfg_.model_id;
    if (req.contains("model") && req.at("model").is_string() && !req.at("model").as_string().empty()) {
        resp_model = req.at("model").as_string();
    }

    GenerateParams gp;
    gp.max_tokens = static_cast<int>(req.at("max_tokens").as_int(512));
    parse_common_sampling(req, cfg_, gp);
    if (req.contains("stop_sequences") && req.at("stop_sequences").is_array()) {
        for (const auto& s : req.at("stop_sequences").as_array()) {
            if (s.is_string()) gp.stop_strings.push_back(s.as_string());
        }
    }

    bool stream = req.at("stream").as_bool(false);
    int64_t now = static_cast<int64_t>(std::time(nullptr));
    uint64_t seq = ++req_seq_;
    std::string msg_id = "msg_" + std::to_string(now) + "_" + std::to_string(seq);
    std::string toolu_prefix = "toolu_" + std::to_string(seq) + "_";

    if (!stream) {
        gp.should_abort = [client_fd]() { return is_client_disconnected(client_fd); };
        GenerateResult res;
        {
            std::lock_guard<std::mutex> lk(engine_mu_);
            res = engine_.generate_chat(msgs, gp, enable_thinking, nullptr, tools_prompt);
        }
        if (res.finish_reason == "abort") return;

        std::string content_text;
        std::string thinking_text;
        std::vector<ParsedToolCall> tool_calls;
        OutputTagParser parser(
            enable_thinking, has_tools, toolu_prefix,
            [&](const std::string& s) { content_text += s; },
            [&](const std::string& s) { thinking_text += s; },
            [&](const ParsedToolCall& tc) { tool_calls.push_back(tc); });
        parser.feed(res.text);
        parser.finish();

        Json content = Json::array();
        if (!thinking_text.empty()) {
            Json blk = Json::object();
            blk["type"] = "thinking";
            blk["thinking"] = thinking_text;
            blk["signature"] = "q4engine";
            content.as_array_mut().push_back(std::move(blk));
        }
        if (!content_text.empty() && !(tool_calls.size() > 0 && is_all_ws(content_text))) {
            Json blk = Json::object();
            blk["type"] = "text";
            blk["text"] = content_text;
            content.as_array_mut().push_back(std::move(blk));
        }
        for (const auto& tc : tool_calls) {
            Json blk = Json::object();
            blk["type"] = "tool_use";
            blk["id"] = tc.id;
            blk["name"] = tc.name;
            blk["input"] = tc.arguments_obj;
            content.as_array_mut().push_back(std::move(blk));
        }
        if (content.size() == 0) {
            Json blk = Json::object();
            blk["type"] = "text";
            blk["text"] = "";
            content.as_array_mut().push_back(std::move(blk));
        }

        Json usage = Json::object();
        usage["input_tokens"] = std::max(0, res.metrics.prompt_tokens - res.metrics.cached_prefix_tokens);
        usage["cache_read_input_tokens"] = res.metrics.cached_prefix_tokens;
        usage["output_tokens"] = res.metrics.generated_tokens;

        std::string stop_reason = !tool_calls.empty()
                                      ? "tool_use"
                                      : ((res.finish_reason == "stop") ? "end_turn" : "max_tokens");

        Json resp = Json::object();
        resp["id"] = msg_id;
        resp["type"] = "message";
        resp["role"] = "assistant";
        resp["model"] = resp_model;
        resp["content"] = std::move(content);
        resp["stop_reason"] = stop_reason;
        resp["stop_sequence"] = nullptr;
        resp["usage"] = std::move(usage);
        send_json_response(client_fd, 200, "OK", resp);
        return;
    }

    // Pre-compute prompt token count for message_start.message.usage (required by Anthropic SDK MessageStream).
    int64_t est_input_tokens = 0;
    {
        const auto& tok = engine_.tokenizer();
        if (tok.is_loaded()) {
            std::string formatted = tok.format_chat(msgs, true, enable_thinking, tools_prompt);
            est_input_tokens = static_cast<int64_t>(tok.encode(formatted, true).size());
        }
    }

    std::lock_guard<std::mutex> lk(engine_mu_);
    if (!send_sse_headers(client_fd)) return;

    bool ok = true;
    gp.should_abort = [client_fd, &ok]() {
        if (!ok || is_client_disconnected(client_fd)) {
            ok = false;
            return true;
        }
        return false;
    };
    auto send_ev = [&](const char* event_name, const Json& data) {
        if (!ok) return;
        ok = send_str(client_fd, std::string("event: ") + event_name + "\ndata: " + data.dump() + "\n\n");
    };

    {
        Json start_usage = Json::object();
        start_usage["input_tokens"] = est_input_tokens;
        start_usage["output_tokens"] = 0;
        Json start_msg = Json::object();
        start_msg["id"] = msg_id;
        start_msg["type"] = "message";
        start_msg["role"] = "assistant";
        start_msg["model"] = resp_model;
        start_msg["content"] = Json::array();
        start_msg["stop_reason"] = nullptr;
        start_msg["stop_sequence"] = nullptr;
        start_msg["usage"] = std::move(start_usage);
        Json ev_start = Json::object();
        ev_start["type"] = "message_start";
        ev_start["message"] = std::move(start_msg);
        send_ev("message_start", ev_start);
    }

    enum class BlockKind { None, Thinking, Text };
    BlockKind cur_block = BlockKind::None;
    int block_index = -1;

    auto close_block = [&]() {
        if (cur_block == BlockKind::None) return;
        if (cur_block == BlockKind::Thinking) {
            Json sig_delta = Json::object();
            sig_delta["type"] = "signature_delta";
            sig_delta["signature"] = "q4engine";
            Json ev = Json::object();
            ev["type"] = "content_block_delta";
            ev["index"] = block_index;
            ev["delta"] = std::move(sig_delta);
            send_ev("content_block_delta", ev);
        }
        Json cb_stop = Json::object();
        cb_stop["type"] = "content_block_stop";
        cb_stop["index"] = block_index;
        send_ev("content_block_stop", cb_stop);
        cur_block = BlockKind::None;
    };

    auto ensure_block = [&](BlockKind kind) {
        if (cur_block == kind) return;
        close_block();
        ++block_index;
        cur_block = kind;
        Json cb_start = Json::object();
        cb_start["type"] = "content_block_start";
        cb_start["index"] = block_index;
        Json blk = Json::object();
        if (kind == BlockKind::Thinking) {
            blk["type"] = "thinking";
            blk["thinking"] = "";
        } else {
            blk["type"] = "text";
            blk["text"] = "";
        }
        cb_start["content_block"] = std::move(blk);
        send_ev("content_block_start", cb_start);
    };

    OutputTagParser parser(
        enable_thinking, has_tools, toolu_prefix,
        [&](const std::string& s) {
            ensure_block(BlockKind::Text);
            Json delta = Json::object();
            delta["type"] = "text_delta";
            delta["text"] = s;
            Json ev = Json::object();
            ev["type"] = "content_block_delta";
            ev["index"] = block_index;
            ev["delta"] = std::move(delta);
            send_ev("content_block_delta", ev);
        },
        [&](const std::string& s) {
            ensure_block(BlockKind::Thinking);
            Json delta = Json::object();
            delta["type"] = "thinking_delta";
            delta["thinking"] = s;
            Json ev = Json::object();
            ev["type"] = "content_block_delta";
            ev["index"] = block_index;
            ev["delta"] = std::move(delta);
            send_ev("content_block_delta", ev);
        },
        [&](const ParsedToolCall& tc) {
            close_block();
            ++block_index;
            Json cb_start = Json::object();
            cb_start["type"] = "content_block_start";
            cb_start["index"] = block_index;
            Json blk = Json::object();
            blk["type"] = "tool_use";
            blk["id"] = tc.id;
            blk["name"] = tc.name;
            blk["input"] = Json::object();
            cb_start["content_block"] = std::move(blk);
            send_ev("content_block_start", cb_start);

            Json delta = Json::object();
            delta["type"] = "input_json_delta";
            delta["partial_json"] = tc.arguments_json;
            Json ev = Json::object();
            ev["type"] = "content_block_delta";
            ev["index"] = block_index;
            ev["delta"] = std::move(delta);
            send_ev("content_block_delta", ev);

            Json cb_stop = Json::object();
            cb_stop["type"] = "content_block_stop";
            cb_stop["index"] = block_index;
            send_ev("content_block_stop", cb_stop);
        });

    GenerateResult res = engine_.generate_chat(
        msgs, gp, enable_thinking,
        [&](int32_t, const std::string& piece) {
            parser.feed(piece);
            return ok;
        },
        tools_prompt);

    if (ok) {
        parser.finish();
        close_block();

        Json md = Json::object();
        md["type"] = "message_delta";
        Json d = Json::object();
        d["stop_reason"] = (parser.tool_call_count() > 0)
                               ? "tool_use"
                               : ((res.finish_reason == "stop") ? "end_turn" : "max_tokens");
        d["stop_sequence"] = nullptr;
        md["delta"] = std::move(d);
        Json u = Json::object();
        u["input_tokens"] = std::max(0, res.metrics.prompt_tokens - res.metrics.cached_prefix_tokens);
        u["cache_read_input_tokens"] = res.metrics.cached_prefix_tokens;
        u["output_tokens"] = res.metrics.generated_tokens;
        md["usage"] = std::move(u);
        send_ev("message_delta", md);

        Json ms = Json::object();
        ms["type"] = "message_stop";
        send_ev("message_stop", ms);
    }
}

} // namespace q4
