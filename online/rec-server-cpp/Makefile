CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O2 -Iinclude -Wall -Wextra -pthread
LDFLAGS ?= -pthread

BUILD_DIR := build
BIN := $(BUILD_DIR)/rec-server-cpp
TEST_BIN := $(BUILD_DIR)/test_core

CORE_SRCS := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
CORE_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))
MAIN_OBJ := $(BUILD_DIR)/main.o

.PHONY: all test run clean

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN): $(CORE_OBJS) $(MAIN_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(TEST_BIN): $(CORE_OBJS) $(BUILD_DIR)/test_core.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_core.o: tests/test_core.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

run: $(BIN)
	./$(BIN) --config ../../conf/local/application.yml

clean:
	rm -rf $(BUILD_DIR)
