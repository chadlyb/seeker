# Builds on the Mac with the Command Line Tools' clang. Metal shaders compile at runtime from
# source, so full Xcode isn't needed.

CC = clang
CFLAGS = -O2 -Wall -Wextra -std=c17
OBJCFLAGS = -O2 -Wall -Wextra -fobjc-arc
FRAMEWORKS = -framework Metal -framework Foundation

BUILD = build

all: $(BUILD)/metal_smoke

$(BUILD)/metal_smoke: src/metal_smoke.m | $(BUILD)
	$(CC) $(OBJCFLAGS) $< -o $@ $(FRAMEWORKS)

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all clean
