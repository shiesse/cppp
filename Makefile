CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -fopenmp -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
BUILD_DIR ?= build
SOURCES := $(wildcard src/*.cpp)
TARGET := $(BUILD_DIR)/cppp

.PHONY: all clean smoke

all: $(TARGET)

$(TARGET): $(SOURCES) $(wildcard include/*.hpp)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) -o $@

smoke: $(TARGET)
	bash tests/smoke.sh

clean:
	rm -rf $(BUILD_DIR)
