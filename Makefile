CXX      := clang++
CXXFLAGS := -std=c++20 -O3 -MMD -MP -Wall -Wextra -Wno-unused-parameter -Isrc -Ibuild
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS  := -framework Metal -framework Foundation -framework Accelerate -lpthread

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/q4engine

CPP_SRCS  := src/config.cpp src/safetensors.cpp src/tokenizer.cpp src/ple_ssd.cpp src/prefix_cache.cpp src/engine.cpp src/server.cpp src/main.cpp
MM_SRCS   := src/metal_runtime.mm src/model.mm

CPP_OBJS  := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
MM_OBJS   := $(patsubst src/%.mm,$(BUILD_DIR)/%.o,$(MM_SRCS))
DEPS      := $(CPP_OBJS:.o=.d) $(MM_OBJS:.o=.d)
METAL_HDR := $(BUILD_DIR)/kernels_metal_src.hpp

.PHONY: all clean test bench

all: $(TARGET)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(METAL_HDR): src/kernels.metal | $(BUILD_DIR)
	@echo '// Auto-generated from src/kernels.metal' > $@
	@echo '#pragma once' >> $@
	@echo 'namespace q4 {' >> $@
	@echo 'static const char kMetalKernelSource[] = R"Q4METAL(' >> $@
	@cat src/kernels.metal >> $@
	@echo ')Q4METAL";' >> $@
	@echo '} // namespace q4' >> $@

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/metal_runtime.o: src/metal_runtime.mm $(METAL_HDR) | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD_DIR)/model.o: src/model.mm | $(BUILD_DIR)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(TARGET): $(CPP_OBJS) $(MM_OBJS)
	$(CXX) $(CPP_OBJS) $(MM_OBJS) $(LDFLAGS) -o $@
	@echo "Built single-binary engine: $(TARGET)"

test: $(TARGET)
	python3 tests/test_contract.py

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
