#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {

struct ChatMessage {
    std::string role;
    std::string content;
};

// Buffers incomplete trailing multi-byte UTF-8 sequences across streamed tokens.
class Utf8StreamDecoder {
public:
    std::string push(const std::string& bytes);
    std::string flush();
    bool has_pending() const { return !pending_.empty(); }

private:
    std::string pending_;
};

class BpeTokenizer {
public:
    BpeTokenizer();
    bool load_from_dir(const std::string& model_dir);
    bool is_loaded() const { return loaded_; }

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Build compact Qwen ChatML tool definition block for injection into the system prompt.
    static std::string format_tools_prompt(const std::vector<std::string>& tool_json_lines);

    // Format messages using Qwen ChatML template (<|im_start|>role\ncontent<|im_end|>\n).
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt = true,
                            bool enable_thinking = false,
                            const std::string& tools_prompt = "") const;

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
    int32_t token_to_id(const std::string& tok) const;

private:
    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::vector<bool> is_special_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // longest first
    std::unordered_map<std::string, int32_t> merge_ranks_;

    // GPT-2 byte-level BPE bijective byte <-> UTF-8 char tables
    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    void init_byte_tables();
    void encode_ordinary(const std::string& piece, std::vector<int32_t>& out) const;
    void bpe_encode_word(const std::string& word, std::vector<int32_t>& out) const;
};

} // namespace q4
