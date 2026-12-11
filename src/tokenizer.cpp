#include "tokenizer.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace q4 {

static void push_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

static size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

BpeTokenizer::BpeTokenizer() { init_byte_tables(); }

void BpeTokenizer::init_byte_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(next_cp++);
        std::string u;
        push_utf8(u, cp);
        byte_to_unicode_[b] = u;
        unicode_to_byte_[u] = static_cast<uint8_t>(b);
    }
}

bool BpeTokenizer::load_from_dir(const std::string& model_dir) {
    std::string path = model_dir + "/tokenizer.json";
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    Json root = Json::parse(ss.str());

    token_to_id_.clear();
    id_to_token_.clear();
    is_special_.clear();
    special_tokens_.clear();
    merge_ranks_.clear();

    const Json& model = root.at("model");
    const Json& vocab = model.at("vocab");
    int32_t max_id = -1;
    for (const auto& [tok, id_j] : vocab.as_object()) {
        int32_t id = static_cast<int32_t>(id_j.as_int());
        if (id > max_id) max_id = id;
    }
    if (root.contains("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& item : root.at("added_tokens").as_array()) {
            int32_t id = static_cast<int32_t>(item.at("id").as_int(-1));
            if (id > max_id) max_id = id;
        }
    }
    id_to_token_.resize(static_cast<size_t>(max_id + 1));
    is_special_.assign(static_cast<size_t>(max_id + 1), false);
    token_to_id_.reserve(static_cast<size_t>(max_id + 1) * 2);

    for (const auto& [tok, id_j] : vocab.as_object()) {
        int32_t id = static_cast<int32_t>(id_j.as_int());
        token_to_id_[tok] = id;
        if (id >= 0) id_to_token_[id] = tok;
    }

    if (root.contains("added_tokens") && root.at("added_tokens").is_array()) {
        for (const auto& item : root.at("added_tokens").as_array()) {
            int32_t id = static_cast<int32_t>(item.at("id").as_int(-1));
            const std::string& content = item.at("content").as_string();
            bool special = item.at("special").as_bool(false);
            if (id >= 0 && !content.empty()) {
                token_to_id_[content] = id;
                id_to_token_[id] = content;
                is_special_[id] = special;
                special_tokens_.emplace_back(content, id);
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    const Json& merges = model.at("merges");
    if (merges.is_array()) {
        merge_ranks_.reserve(merges.size() * 2);
        int32_t rank = 0;
        for (const auto& m : merges.as_array()) {
            if (m.is_string()) {
                merge_ranks_.emplace(m.as_string(), rank++);
            } else if (m.is_array() && m.size() == 2) {
                merge_ranks_.emplace(m[0].as_string() + " " + m[1].as_string(), rank++);
            }
        }
    }
    loaded_ = true;
    return true;
}

int32_t BpeTokenizer::token_to_id(const std::string& tok) const {
    auto it = token_to_id_.find(tok);
    return it == token_to_id_.end() ? -1 : it->second;
}

// Qwen GPT-2-style pre-tokenization splitter (letters, single digits, punctuation, whitespace/newlines).
static std::vector<std::string> pretokenize_qwen(const std::string& text) {
    std::vector<std::string> pieces;
    size_t n = text.size();
    size_t i = 0;
    auto is_ascii_letter = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    };
    auto is_ascii_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto is_space = [](unsigned char c) { return c == ' ' || c == '\t'; };
    auto is_newline = [](unsigned char c) { return c == '\r' || c == '\n'; };

    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        // English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if (c == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            char c2 = (i + 2 < n) ? static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2]))) : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pieces.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                pieces.push_back(text.substr(i, 3));
                i += 3;
                continue;
            }
        }
        // Single digit (Qwen splits digits individually!)
        if (is_ascii_digit(c)) {
            pieces.push_back(text.substr(i, 1));
            ++i;
            continue;
        }
        // Newlines (with optional leading spaces)
        if (is_newline(c)) {
            size_t j = i;
            while (j < n && is_newline(static_cast<unsigned char>(text[j]))) ++j;
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Optional single leading non-letter/non-digit (typically space) + word letters/non-ASCII UTF-8
        if (is_ascii_letter(c) || c >= 0x80) {
            size_t j = i;
            while (j < n) {
                unsigned char cj = static_cast<unsigned char>(text[j]);
                if (is_ascii_letter(cj)) {
                    ++j;
                } else if (cj >= 0x80) {
                    size_t clen = utf8_char_len(cj);
                    j += std::min(clen, n - j);
                } else {
                    break;
                }
            }
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_space(c)) {
            size_t j = i;
            while (j < n && is_space(static_cast<unsigned char>(text[j]))) ++j;
            // If trailing single space precedes letters/non-ASCII, attach it to that word.
            if (j < n) {
                unsigned char nxt = static_cast<unsigned char>(text[j]);
                if (is_ascii_letter(nxt) || nxt >= 0x80) {
                    if (j - i > 1) {
                        pieces.push_back(text.substr(i, j - i - 1));
                        i = j - 1;
                    }
                    size_t k = j;
                    while (k < n) {
                        unsigned char ck = static_cast<unsigned char>(text[k]);
                        if (is_ascii_letter(ck)) ++k;
                        else if (ck >= 0x80) k += std::min(utf8_char_len(ck), n - k);
                        else break;
                    }
                    pieces.push_back(text.substr(i, k - i));
                    i = k;
                    continue;
                }
                if (is_newline(nxt)) {
                    while (j < n && is_newline(static_cast<unsigned char>(text[j]))) ++j;
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Punctuation run (optionally followed by newlines)
        size_t j = i;
        while (j < n) {
            unsigned char cj = static_cast<unsigned char>(text[j]);
            if (is_ascii_letter(cj) || is_ascii_digit(cj) || is_space(cj) || is_newline(cj) || cj >= 0x80) break;
            ++j;
        }
        while (j < n && is_newline(static_cast<unsigned char>(text[j]))) ++j;
        pieces.push_back(text.substr(i, j - i));
        i = j;
    }
    return pieces;
}

void BpeTokenizer::bpe_encode_word(const std::string& word, std::vector<int32_t>& out) const {
    if (word.empty()) return;
    std::vector<std::string> syms;
    syms.reserve(word.size());
    for (unsigned char b : word) {
        syms.push_back(byte_to_unicode_[b]);
    }
    if (syms.size() == 1) {
        auto it = token_to_id_.find(syms[0]);
        if (it != token_to_id_.end()) out.push_back(it->second);
        return;
    }

    while (syms.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_pos = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string pair = syms[i] + " " + syms[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_pos == std::string::npos) break;

        // Merge all non-overlapping occurrences of the winning pair left-to-right.
        std::string a = syms[best_pos];
        std::string b = syms[best_pos + 1];
        std::string merged = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(std::move(syms[i]));
                ++i;
            }
        }
        syms = std::move(next);
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) out.push_back(it->second);
    }
}

void BpeTokenizer::encode_ordinary(const std::string& piece, std::vector<int32_t>& out) const {
    auto words = pretokenize_qwen(piece);
    for (const auto& w : words) {
        bpe_encode_word(w, out);
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;
    if (!parse_special || special_tokens_.empty()) {
        encode_ordinary(text, out);
        return out;
    }

    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_idx = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& [st, sid] : special_tokens_) {
            size_t found = text.find(st, pos);
            if (found != std::string::npos &&
                (found < best_idx || (found == best_idx && st.size() > best_len))) {
                best_idx = found;
                best_len = st.size();
                best_id = sid;
            }
        }
        if (best_idx == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_idx > pos) {
            encode_ordinary(text.substr(pos, best_idx - pos), out);
        }
        out.push_back(best_id);
        pos = best_idx + best_len;
    }
    return out;
}

std::string BpeTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    if (skip_special && is_special_[id]) return "";
    const std::string& tok = id_to_token_[id];
    if (is_special_[id]) return tok;

    std::string bytes;
    bytes.reserve(tok.size());
    for (size_t i = 0; i < tok.size();) {
        size_t clen = utf8_char_len(static_cast<unsigned char>(tok[i]));
        std::string ch = tok.substr(i, std::min(clen, tok.size() - i));
        auto it = unicode_to_byte_.find(ch);
        if (it != unicode_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            bytes += ch;
        }
        i += ch.size();
    }
    return bytes;
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id, skip_special);
    return out;
}

std::string Utf8StreamDecoder::push(const std::string& bytes) {
    if (bytes.empty()) return "";
    pending_ += bytes;
    const size_t n = pending_.size();
    size_t i = 0;

    auto is_cont = [](unsigned char c) -> bool { return (c & 0xC0u) == 0x80u; };

    while (i < n) {
        unsigned char b0 = static_cast<unsigned char>(pending_[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) break;
            unsigned char b1 = static_cast<unsigned char>(pending_[i + 1]);
            i += is_cont(b1) ? 2 : 1;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) break;
            unsigned char b1 = static_cast<unsigned char>(pending_[i + 1]);
            bool b1_ok = is_cont(b1) &&
                         !(b0 == 0xE0u && b1 < 0xA0u) &&
                         !(b0 == 0xEDu && b1 >= 0xA0u);
            if (!b1_ok) {
                ++i;
                continue;
            }
            if (i + 2 >= n) break;
            unsigned char b2 = static_cast<unsigned char>(pending_[i + 2]);
            i += is_cont(b2) ? 3 : 2;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) break;
            unsigned char b1 = static_cast<unsigned char>(pending_[i + 1]);
            bool b1_ok = is_cont(b1) &&
                         !(b0 == 0xF0u && b1 < 0x90u) &&
                         !(b0 == 0xF4u && b1 >= 0x90u);
            if (!b1_ok) {
                ++i;
                continue;
            }
            if (i + 2 >= n) break;
            unsigned char b2 = static_cast<unsigned char>(pending_[i + 2]);
            if (!is_cont(b2)) {
                i += 2;
                continue;
            }
            if (i + 3 >= n) break;
            unsigned char b3 = static_cast<unsigned char>(pending_[i + 3]);
            i += is_cont(b3) ? 4 : 3;
            continue;
        }
        // Invalid UTF-8 lead byte (0x80..0xC1 or 0xF5..0xFF): emit rather than stalling.
        ++i;
    }

    if (i == 0) return "";
    std::string out = pending_.substr(0, i);
    pending_.erase(0, i);
    return out;
}

std::string Utf8StreamDecoder::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

std::string BpeTokenizer::format_tools_prompt(const std::vector<std::string>& tool_json_lines) {
    if (tool_json_lines.empty()) return "";
    std::string out =
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n";
    for (const auto& line : tool_json_lines) {
        out += line;
        out.push_back('\n');
    }
    out +=
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        "</tool_call>";
    return out;
}

std::string BpeTokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                      bool add_generation_prompt,
                                      bool enable_thinking,
                                      const std::string& tools_prompt) const {
    std::string out;
    bool injected_tools = tools_prompt.empty();
    if (!injected_tools) {
        if (!messages.empty() && messages[0].role == "system") {
            std::string sys = messages[0].content;
            if (!sys.empty()) sys += "\n\n";
            sys += tools_prompt;
            out += "<|im_start|>system\n" + sys + "<|im_end|>\n";
            injected_tools = true;
            for (size_t i = 1; i < messages.size(); ++i) {
                out += "<|im_start|>" + messages[i].role + "\n" + messages[i].content + "<|im_end|>\n";
            }
        } else {
            out += "<|im_start|>system\n" + tools_prompt + "<|im_end|>\n";
            injected_tools = true;
            for (const auto& m : messages) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
        }
    } else {
        for (const auto& m : messages) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) {
            out += "<think>\n\n</think>\n\n";
        }
    }
    return out;
}

} // namespace q4
