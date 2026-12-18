// Package yamlmini 提供一份最小 YAML 子集解析器。
//
// 模块：配置解析
// 作用：只解析本仓库 conf 里出现的形态（缩进映射、标量、行内空列表/流式列表、注释），
// 避免为两个配置文件引入第三方依赖。
package yamlmini

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// ParseFile 读取并解析 YAML 文件。
func ParseFile(path string) (map[string]any, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(string(raw))
}

// Parse 解析 YAML 文本。
func Parse(src string) (map[string]any, error) {
	type frame struct {
		indent int
		node   map[string]any
	}
	root := map[string]any{}
	stack := []frame{{indent: -1, node: root}}

	for _, raw := range strings.Split(src, "\n") {
		line := stripComment(strings.TrimRight(raw, "\r"))
		if strings.TrimSpace(line) == "" {
			continue
		}
		indent := len(line) - len(strings.TrimLeft(line, " "))
		text := strings.TrimSpace(line)
		if strings.HasPrefix(text, "- ") || text == "-" {
			return nil, fmt.Errorf("yamlmini: block sequences are not supported: %q", text)
		}
		key, value, ok := strings.Cut(text, ":")
		if !ok {
			return nil, fmt.Errorf("yamlmini: expected key: value, got %q", text)
		}
		key = strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		for len(stack) > 1 && indent <= stack[len(stack)-1].indent {
			stack = stack[:len(stack)-1]
		}
		parent := stack[len(stack)-1].node
		if value == "" {
			child := map[string]any{}
			parent[key] = child
			stack = append(stack, frame{indent: indent, node: child})
			continue
		}
		parent[key] = parseScalar(value)
	}
	return root, nil
}

func stripComment(line string) string {
	inSingle, inDouble := false, false
	for i := 0; i < len(line); i++ {
		switch line[i] {
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle {
				inDouble = !inDouble
			}
		case '#':
			if !inSingle && !inDouble && (i == 0 || line[i-1] == ' ' || line[i-1] == '\t') {
				return strings.TrimRight(line[:i], " ")
			}
		}
	}
	return line
}

func parseScalar(value string) any {
	value = strings.TrimSpace(value)
	if value == "[]" {
		return []any{}
	}
	if strings.HasPrefix(value, "[") && strings.HasSuffix(value, "]") {
		inner := strings.TrimSpace(value[1 : len(value)-1])
		items := []any{}
		if inner == "" {
			return items
		}
		for _, part := range strings.Split(inner, ",") {
			items = append(items, parseScalar(part))
		}
		return items
	}
	if len(value) >= 2 {
		if (value[0] == '"' && value[len(value)-1] == '"') || (value[0] == '\'' && value[len(value)-1] == '\'') {
			return value[1 : len(value)-1]
		}
	}
	switch strings.ToLower(value) {
	case "true":
		return true
	case "false":
		return false
	case "null", "~":
		return nil
	}
	if i, err := strconv.Atoi(value); err == nil {
		return i
	}
	if f, err := strconv.ParseFloat(value, 64); err == nil {
		return f
	}
	return value
}

// String 取字符串值。
func String(m map[string]any, key string) string {
	if value, ok := m[key]; ok {
		if text, ok := value.(string); ok {
			return text
		}
	}
	return ""
}

// Int 取整数值。
func Int(m map[string]any, key string) int {
	switch value := m[key].(type) {
	case int:
		return value
	case float64:
		return int(value)
	}
	return 0
}

// Float 取浮点值。
func Float(m map[string]any, key string) float64 {
	switch value := m[key].(type) {
	case int:
		return float64(value)
	case float64:
		return value
	}
	return 0.0
}

// Bool 取布尔值。
func Bool(m map[string]any, key string) bool {
	if value, ok := m[key].(bool); ok {
		return value
	}
	return false
}

// Map 取子映射。
func Map(m map[string]any, key string) map[string]any {
	if value, ok := m[key].(map[string]any); ok {
		return value
	}
	return map[string]any{}
}

// Strings 取字符串列表。
func Strings(m map[string]any, key string) []string {
	raw, ok := m[key].([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		if text, ok := item.(string); ok {
			out = append(out, text)
		}
	}
	return out
}
