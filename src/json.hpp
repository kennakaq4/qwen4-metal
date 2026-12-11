#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4 {

class Json {
public:
    enum class Type { Null, Bool, Int, Double, String, Array, Object };

    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json, std::less<>>;

    Json() : type_(Type::Null) {}
    Json(std::nullptr_t) : type_(Type::Null) {}
    Json(bool b) : type_(Type::Bool), bool_val_(b) {}
    Json(int v) : type_(Type::Int), int_val_(v) {}
    Json(int64_t v) : type_(Type::Int), int_val_(v) {}
    Json(uint64_t v) : type_(Type::Int), int_val_(static_cast<int64_t>(v)) {}
    Json(double d) : type_(Type::Double), dbl_val_(d) {}
    Json(const char* s) : type_(Type::String), str_val_(s) {}
    Json(std::string s) : type_(Type::String), str_val_(std::move(s)) {}
    Json(Array a) : type_(Type::Array), arr_val_(std::move(a)) {}
    Json(Object o) : type_(Type::Object), obj_val_(std::move(o)) {}

    static Json object() { return Json(Object{}); }
    static Json array() { return Json(Array{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_int() const { return type_ == Type::Int; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::Double; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? bool_val_ : def; }
    int64_t as_int(int64_t def = 0) const {
        if (type_ == Type::Int) return int_val_;
        if (type_ == Type::Double) return static_cast<int64_t>(dbl_val_);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type_ == Type::Double) return dbl_val_;
        if (type_ == Type::Int) return static_cast<double>(int_val_);
        return def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return is_string() ? str_val_ : empty;
    }
    const Array& as_array() const {
        static const Array empty;
        return is_array() ? arr_val_ : empty;
    }
    Array& as_array_mut() {
        if (type_ != Type::Array) {
            type_ = Type::Array;
            arr_val_.clear();
        }
        return arr_val_;
    }
    const Object& as_object() const {
        static const Object empty;
        return is_object() ? obj_val_ : empty;
    }
    Object& as_object_mut() {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_val_.clear();
        }
        return obj_val_;
    }

    bool contains(std::string_view key) const {
        return is_object() && obj_val_.find(key) != obj_val_.end();
    }

    const Json& at(std::string_view key) const {
        static const Json kNull;
        if (!is_object()) return kNull;
        auto it = obj_val_.find(key);
        return it == obj_val_.end() ? kNull : it->second;
    }

    Json& operator[](const std::string& key) {
        if (type_ != Type::Object) {
            type_ = Type::Object;
            obj_val_.clear();
        }
        return obj_val_[key];
    }

    const Json& operator[](size_t i) const {
        static const Json kNull;
        if (!is_array() || i >= arr_val_.size()) return kNull;
        return arr_val_[i];
    }

    size_t size() const {
        if (type_ == Type::Array) return arr_val_.size();
        if (type_ == Type::Object) return obj_val_.size();
        if (type_ == Type::String) return str_val_.size();
        return 0;
    }

    static Json parse(std::string_view text) {
        Parser p{text, 0};
        Json v = p.parse_value();
        p.skip_ws();
        if (p.pos != text.size()) {
            throw std::runtime_error("JSON trailing characters at byte " + std::to_string(p.pos));
        }
        return v;
    }

    std::string dump() const {
        std::string out;
        out.reserve(128);
        dump_to(out);
        return out;
    }

private:
    Type type_ = Type::Null;
    bool bool_val_ = false;
    int64_t int_val_ = 0;
    double dbl_val_ = 0.0;
    std::string str_val_;
    Array arr_val_;
    Object obj_val_;

    static void append_utf8(std::string& out, uint32_t cp) {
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

    struct Parser {
        std::string_view s;
        size_t pos;

        void skip_ws() {
            while (pos < s.size()) {
                unsigned char c = static_cast<unsigned char>(s[pos]);
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    ++pos;
                } else {
                    break;
                }
            }
        }

        char peek() {
            skip_ws();
            if (pos >= s.size()) throw std::runtime_error("Unexpected end of JSON");
            return s[pos];
        }

        uint32_t parse_hex4() {
            if (pos + 4 > s.size()) throw std::runtime_error("Truncated \\u escape in JSON");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = s[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
                else throw std::runtime_error("Invalid hex digit in \\u escape");
            }
            return v;
        }

        std::string parse_string() {
            skip_ws();
            if (pos >= s.size() || s[pos] != '"') throw std::runtime_error("Expected '\"'");
            ++pos;
            std::string out;
            while (pos < s.size()) {
                char c = s[pos++];
                if (c == '"') return out;
                if (c == '\\') {
                    if (pos >= s.size()) throw std::runtime_error("Truncated JSON escape");
                    char e = s[pos++];
                    switch (e) {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = parse_hex4();
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 2 <= s.size() &&
                                s[pos] == '\\' && s[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t low = parse_hex4();
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                            append_utf8(out, cp);
                            break;
                        }
                        default:
                            throw std::runtime_error(std::string("Invalid JSON escape \\") + e);
                    }
                } else {
                    out.push_back(c);
                }
            }
            throw std::runtime_error("Unterminated JSON string");
        }

        Json parse_number() {
            size_t start = pos;
            bool is_float = false;
            if (pos < s.size() && s[pos] == '-') ++pos;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            if (pos < s.size() && s[pos] == '.') {
                is_float = true;
                ++pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                is_float = true;
                ++pos;
                if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            std::string tok(s.substr(start, pos - start));
            if (is_float) {
                char* end = nullptr;
                double d = std::strtod(tok.c_str(), &end);
                if (end != tok.c_str() + tok.size()) throw std::runtime_error("Invalid JSON float: " + tok);
                return Json(d);
            }
            char* end = nullptr;
            long long v = std::strtoll(tok.c_str(), &end, 10);
            if (end != tok.c_str() + tok.size()) throw std::runtime_error("Invalid JSON int: " + tok);
            return Json(static_cast<int64_t>(v));
        }

        Json parse_value() {
            char c = peek();
            if (c == '"') return Json(parse_string());
            if (c == '{') {
                ++pos;
                Object obj;
                if (peek() == '}') {
                    ++pos;
                    return Json(std::move(obj));
                }
                while (true) {
                    std::string k = parse_string();
                    if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
                    ++pos;
                    Json v = parse_value();
                    obj.emplace(std::move(k), std::move(v));
                    char sep = peek();
                    if (sep == ',') {
                        ++pos;
                    } else if (sep == '}') {
                        ++pos;
                        break;
                    } else {
                        throw std::runtime_error("Expected ',' or '}' in JSON object");
                    }
                }
                return Json(std::move(obj));
            }
            if (c == '[') {
                ++pos;
                Array arr;
                if (peek() == ']') {
                    ++pos;
                    return Json(std::move(arr));
                }
                while (true) {
                    arr.push_back(parse_value());
                    char sep = peek();
                    if (sep == ',') {
                        ++pos;
                    } else if (sep == ']') {
                        ++pos;
                        break;
                    } else {
                        throw std::runtime_error("Expected ',' or ']' in JSON array");
                    }
                }
                return Json(std::move(arr));
            }
            if (c == 't' && s.substr(pos, 4) == "true") {
                pos += 4;
                return Json(true);
            }
            if (c == 'f' && s.substr(pos, 5) == "false") {
                pos += 5;
                return Json(false);
            }
            if (c == 'n' && s.substr(pos, 4) == "null") {
                pos += 4;
                return Json(nullptr);
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                return parse_number();
            }
            throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
        }
    };

    static void escape_string(const std::string& in, std::string& out) {
        out.push_back('"');
        for (unsigned char c : in) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out) const {
        switch (type_) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += (bool_val_ ? "true" : "false"); break;
            case Type::Int: out += std::to_string(int_val_); break;
            case Type::Double: {
                if (std::isnan(dbl_val_) || std::isinf(dbl_val_)) {
                    out += "null";
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.17g", dbl_val_);
                    out += buf;
                }
                break;
            }
            case Type::String: escape_string(str_val_, out); break;
            case Type::Array:
                out.push_back('[');
                for (size_t i = 0; i < arr_val_.size(); ++i) {
                    if (i) out.push_back(',');
                    arr_val_[i].dump_to(out);
                }
                out.push_back(']');
                break;
            case Type::Object:
                out.push_back('{');
                bool first = true;
                for (const auto& [k, v] : obj_val_) {
                    if (!first) out.push_back(',');
                    first = false;
                    escape_string(k, out);
                    out.push_back(':');
                    v.dump_to(out);
                }
                out.push_back('}');
                break;
        }
    }
};

} // namespace q4
