# Builds on the Mac with the Command Line Tools' clang. Metal shaders compile at runtime from
# source, so full Xcode isn't needed.

CC = clang
CFLAGS = -O2 -g -Wall -Wextra -std=c17
OBJCFLAGS = -O2 -g -Wall -Wextra -fobjc-arc
FRAMEWORKS = -framework Metal -framework Foundation

BUILD = build
CORE = $(BUILD)/json.o $(BUILD)/safetensors.o $(BUILD)/build.o $(BUILD)/gpu.o $(BUILD)/resident.o $(BUILD)/npy.o $(BUILD)/readq.o $(BUILD)/engine.o

all: $(BUILD)/metal_smoke $(BUILD)/dsn_inspect $(BUILD)/dsn_kernels $(BUILD)/dsn_layer_test $(BUILD)/dsn_run $(BUILD)/dsn_batch_test $(BUILD)/dsn_draft_test $(BUILD)/dsn_gen $(BUILD)/dsn_pread $(BUILD)/libdsnative.dylib

$(BUILD)/%.o: src/%.c src/*.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.m src/*.h | $(BUILD)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(BUILD)/metal_smoke: src/metal_smoke.m | $(BUILD)
	$(CC) $(OBJCFLAGS) $< -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_inspect: $(BUILD)/dsn_inspect.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_kernels: $(BUILD)/dsn_kernels.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_layer_test: $(BUILD)/dsn_layer_test.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_batch_test: $(BUILD)/dsn_batch_test.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_draft_test: $(BUILD)/dsn_draft_test.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_gen: $(BUILD)/dsn_gen.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_run: $(BUILD)/dsn_run.o $(CORE)
	$(CC) $^ -o $@ $(FRAMEWORKS)

$(BUILD)/dsn_pread: $(BUILD)/dsn_pread.o
	$(CC) $^ -o $@

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all clean

# the engine as a library for other languages (src/dsnative.h; server/native_llm.py)
$(BUILD)/libdsnative.dylib: $(BUILD)/dsnative.o $(CORE)
	$(CC) -dynamiclib -install_name @rpath/libdsnative.dylib $^ -o $@ $(FRAMEWORKS)
