#include "rec/yamlmini.hpp"

#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rec::yamlmini {
namespace {

struct Node {
    std::vector<std::pair<std::string, std::unique_ptr<Node>>> children;
    json::Value scalar;
    bool hasScalar = false;

    Node* child(const std::string& key) {
        for (auto& entry : children) {
            if (entry.first == key) return entry.second.get();
        }
        children.push_back({key, std::make_unique<Node>()});
        return children.back().second.get();
    }
};

std::string trimRight(const std::string& value) {
    size_t end = value.size();
    while (end > 0 && (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\r')) --end;
    return value.substr(0, end);
}

std::string trim(const std::string& value) {
    size_t start = 0;
    size_t end = value.size();
    while (start < end && (value[start] == ' ' || value[start] == '\t')) ++start;
    while (end > start && (value[end - 1] == ' ' || value[end - 1] == '\t')) --end;
    return value.substr(start, end - start);
}

std::string stripComment(const std::string& line) {
    bool inSingle = false;
    bool inDouble = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\'' && !inDouble) inSingle = !inSingle;
        else if (c == '"' && !inSingle) inDouble = !inDouble;
        else if (c == '#' && !inSingle && !inDouble && (i == 0 || line[i - 1] == ' ' || line[i - 1] == '\t')) {
            return trimRight(line.substr(0, i));
        }
    }
    return line;
}

json::Value parseScalar(const std::string& raw) {
    std::string value = trim(raw);
    if (value == "[]") return json::Value::arrayValue();
    if (value.size() >= 2 && value.front() == '[' && value.back() == ']') {
        json::Value array = json::Value::arrayValue();
        std::string inner = trim(value.substr(1, value.size() - 2));
        if (!inner.empty()) {
            std::stringstream stream(inner);
            std::string part;
            while (std::getline(stream, part, ',')) {
                array.push(parseScalar(part));
            }
        }
        return array;
    }
    if (value.size() >= 2 &&
        ((value.front() == '"' && value.back() == '"') || (value.front() == '\'' && value.back() == '\''))) {
        return json::Value::of(value.substr(1, value.size() - 2));
    }
    if (value == "true") return json::Value::of(true);
    if (value == "false") return json::Value::of(false);
    if (value == "null" || value == "~") return json::Value::null();
    try {
        size_t consumed = 0;
        int number = std::stoi(value, &consumed);
        if (consumed == value.size()) return json::Value::of(number);
    } catch (...) {
    }
    try {
        size_t consumed = 0;
        double number = std::stod(value, &consumed);
        if (consumed == value.size()) return json::Value::of(number);
    } catch (...) {
    }
    return json::Value::of(value);
}

json::Value convert(const Node& node) {
    if (node.hasScalar) return node.scalar;
    json::Value object = json::Value::objectValue();
    for (const auto& entry : node.children) {
        object.set(entry.first, convert(*entry.second));
    }
    return object;
}

}  // namespace

json::Value parse(const std::string& source) {
    Node root;
    struct Frame {
        int indent;
        Node* node;
    };
    std::vector<Frame> stack;
    stack.push_back({-1, &root});

    std::stringstream stream(source);
    std::string rawLine;
    while (std::getline(stream, rawLine)) {
        std::string line = stripComment(trimRight(rawLine));
        std::string text = trim(line);
        if (text.empty()) continue;
        if (text.rfind("- ", 0) == 0) {
            throw std::runtime_error("yamlmini: block sequences unsupported");
        }
        int indent = 0;
        while (indent < static_cast<int>(line.size()) && line[indent] == ' ') ++indent;

        size_t colon = text.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("yamlmini: expected key: value");
        }
        std::string key = trim(text.substr(0, colon));
        std::string value = trim(text.substr(colon + 1));

        while (stack.size() > 1 && indent <= stack.back().indent) stack.pop_back();
        Node* parent = stack.back().node;
        Node* child = parent->child(key);
        if (value.empty()) {
            stack.push_back({indent, child});
        } else {
            child->hasScalar = true;
            child->scalar = parseScalar(value);
        }
    }
    return convert(root);
}

json::Value parseFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("yamlmini: cannot open " + path);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return parse(buffer.str());
}

}  // namespace rec::yamlmini
