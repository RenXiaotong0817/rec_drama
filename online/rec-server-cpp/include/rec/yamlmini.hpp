// 模块：最小 YAML 子集解析
// 作用：只解析 conf 中出现的缩进映射/标量/注释，输出 json::Value 对象。
#pragma once

#include <string>

#include "rec/json.hpp"

namespace rec::yamlmini {

json::Value parseFile(const std::string& path);
json::Value parse(const std::string& source);

}  // namespace rec::yamlmini
