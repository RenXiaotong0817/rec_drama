// 模块：极简 JSON
// 作用：artifact 读取与 HTTP 响应输出所需的最小 JSON 解析/序列化（无第三方依赖）。
// 说明：对象保持插入顺序（vector<pair>），便于实验层按 YAML 顺序遍历分桶。
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rec::json {

struct Value;
using Object = std::vector<std::pair<std::string, Value>>;
using Array = std::vector<Value>;

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::shared_ptr<Array> array;
    std::shared_ptr<Object> object;

    Value() = default;
    static Value null() { return Value(); }
    static Value of(bool value) { Value v; v.type = Type::Bool; v.boolean = value; return v; }
    static Value of(double value) { Value v; v.type = Type::Number; v.number = value; return v; }
    static Value of(int value) { return of(static_cast<double>(value)); }
    static Value of(const char* value) { return of(std::string(value)); }
    static Value of(const std::string& value) { Value v; v.type = Type::String; v.text = value; return v; }
    static Value arrayValue() { Value v; v.type = Type::Array; v.array = std::make_shared<Array>(); return v; }
    static Value objectValue() { Value v; v.type = Type::Object; v.object = std::make_shared<Object>(); return v; }

    bool isNull() const { return type == Type::Null; }
    bool isObject() const { return type == Type::Object && object != nullptr; }
    bool isArray() const { return type == Type::Array && array != nullptr; }
    bool isString() const { return type == Type::String; }
    bool isNumber() const { return type == Type::Number; }

    std::string asString(const std::string& fallback = "") const {
        return type == Type::String ? text : fallback;
    }
    double asDouble(double fallback = 0.0) const {
        if (type == Type::Number) return number;
        if (type == Type::Bool) return boolean ? 1.0 : 0.0;
        return fallback;
    }
    int asInt(int fallback = 0) const {
        if (type == Type::Number) return static_cast<int>(number);
        if (type == Type::Bool) return boolean ? 1 : 0;
        return fallback;
    }
    bool asBool(bool fallback = false) const {
        if (type == Type::Bool) return boolean;
        if (type == Type::Number) return number != 0.0;
        if (type == Type::String) return text == "true" || text == "1";
        return fallback;
    }

    const Value& get(const std::string& key) const {
        static const Value empty;
        if (!isObject()) return empty;
        for (const auto& entry : *object) {
            if (entry.first == key) return entry.second;
        }
        return empty;
    }
    bool has(const std::string& key) const {
        if (!isObject()) return false;
        for (const auto& entry : *object) {
            if (entry.first == key) return true;
        }
        return false;
    }
    void set(const std::string& key, Value value) {
        if (!isObject()) { *this = objectValue(); }
        for (auto& entry : *object) {
            if (entry.first == key) { entry.second = std::move(value); return; }
        }
        object->emplace_back(key, std::move(value));
    }
    void push(Value value) {
        if (!isArray()) { *this = arrayValue(); }
        array->push_back(std::move(value));
    }
    size_t size() const {
        if (isArray()) return array->size();
        if (isObject()) return object->size();
        return 0;
    }
    const Object& entries() const {
        static const Object empty;
        return isObject() ? *object : empty;
    }
    const Array& items() const {
        static const Array empty;
        return isArray() ? *array : empty;
    }

    std::string serialize() const {
        std::string out;
        serializeInto(out);
        return out;
    }

    void serializeInto(std::string& out) const {
        switch (type) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += boolean ? "true" : "false"; break;
            case Type::Number: appendNumber(out, number); break;
            case Type::String: appendString(out, text); break;
            case Type::Array: {
                out += '[';
                bool first = true;
                for (const auto& item : items()) {
                    if (!first) out += ',';
                    first = false;
                    item.serializeInto(out);
                }
                out += ']';
                break;
            }
            case Type::Object: {
                out += '{';
                bool first = true;
                for (const auto& entry : entries()) {
                    if (!first) out += ',';
                    first = false;
                    appendString(out, entry.first);
                    out += ':';
                    entry.second.serializeInto(out);
                }
                out += '}';
                break;
            }
        }
    }

    static void appendNumber(std::string& out, double value) {
        if (std::isnan(value) || std::isinf(value)) { out += "0"; return; }
        if (value == static_cast<long long>(value) && std::fabs(value) < 1e15) {
            out += std::to_string(static_cast<long long>(value));
            return;
        }
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.10g", value);
        out += buffer;
    }

    static void appendString(std::string& out, const std::string& value) {
        out += '"';
        for (char c : value) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        char buffer[8];
                        std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                        out += buffer;
                    } else {
                        out += c;
                    }
            }
        }
        out += '"';
    }
};

class Parser {
public:
    explicit Parser(const std::string& input) : input_(input) {}

    Value parse() {
        skipWhitespace();
        Value value = parseValue();
        skipWhitespace();
        return value;
    }

private:
    const std::string& input_;
    size_t pos_ = 0;

    void skipWhitespace() {
        while (pos_ < input_.size()) {
            char c = input_[pos_];
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') { ++pos_; continue; }
            break;
        }
    }

    char peek() const {
        if (pos_ >= input_.size()) throw std::runtime_error("json: unexpected end");
        return input_[pos_];
    }

    char take() {
        char c = peek();
        ++pos_;
        return c;
    }

    void expect(char expected) {
        char c = take();
        if (c != expected) throw std::runtime_error(std::string("json: expected ") + expected);
    }

    Value parseValue() {
        skipWhitespace();
        char c = peek();
        switch (c) {
            case '{': return parseObject();
            case '[': return parseArray();
            case '"': return Value::of(parseString());
            case 't': literal("true"); return Value::of(true);
            case 'f': literal("false"); return Value::of(false);
            case 'n': literal("null"); return Value::null();
            default: return Value::of(parseNumber());
        }
    }

    void literal(const char* text) {
        for (const char* p = text; *p; ++p) {
            if (take() != *p) throw std::runtime_error("json: invalid literal");
        }
    }

    Value parseObject() {
        expect('{');
        Value value = Value::objectValue();
        skipWhitespace();
        if (peek() == '}') { ++pos_; return value; }
        while (true) {
            skipWhitespace();
            std::string key = parseString();
            skipWhitespace();
            expect(':');
            Value item = parseValue();
            value.object->emplace_back(std::move(key), std::move(item));
            skipWhitespace();
            char c = take();
            if (c == ',') continue;
            if (c == '}') break;
            throw std::runtime_error("json: invalid object");
        }
        return value;
    }

    Value parseArray() {
        expect('[');
        Value value = Value::arrayValue();
        skipWhitespace();
        if (peek() == ']') { ++pos_; return value; }
        while (true) {
            Value item = parseValue();
            value.array->push_back(std::move(item));
            skipWhitespace();
            char c = take();
            if (c == ',') continue;
            if (c == ']') break;
            throw std::runtime_error("json: invalid array");
        }
        return value;
    }

    std::string parseString() {
        expect('"');
        std::string out;
        while (true) {
            char c = take();
            if (c == '"') break;
            if (c != '\\') { out += c; continue; }
            char esc = take();
            switch (esc) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned code = 0;
                    for (int i = 0; i < 4; ++i) {
                        char hex = take();
                        code <<= 4;
                        if (hex >= '0' && hex <= '9') code |= static_cast<unsigned>(hex - '0');
                        else if (hex >= 'a' && hex <= 'f') code |= static_cast<unsigned>(hex - 'a' + 10);
                        else if (hex >= 'A' && hex <= 'F') code |= static_cast<unsigned>(hex - 'A' + 10);
                    }
                    appendUtf8(out, code);
                    break;
                }
                default: throw std::runtime_error("json: invalid escape");
            }
        }
        return out;
    }

    static void appendUtf8(std::string& out, unsigned code) {
        if (code <= 0x7F) {
            out += static_cast<char>(code);
        } else if (code <= 0x7FF) {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }

    double parseNumber() {
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < input_.size()) {
            char c = input_[pos_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                ++pos_;
                continue;
            }
            break;
        }
        std::string token = input_.substr(start, pos_ - start);
        if (token.empty()) throw std::runtime_error("json: invalid number");
        return std::stod(token);
    }
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace rec::json
