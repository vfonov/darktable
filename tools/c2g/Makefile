# Build and test the standalone c2g prototype (no darktable dependencies).
#   make test   - C unit tests + Python reference/validation tests
#   make cli    - build the c2g_cli tool
#   make clrun  - build cltest/c2g_clrun (runs data/kernels/c2g.cl on any OpenCL platform)
#   make itest  - darktable-cli integration tests (needs /opt/darktable-c2g, builds cli and clrun)

CC      ?= gcc
CFLAGS  ?= -std=c99 -O2 -g -Wall -Wextra -fopenmp -D_POSIX_C_SOURCE=200809L
IOP     := ../../src/iop
BUILD   := build
PY      ?= python3

KERNELS := $(abspath ../../data/kernels)

.PHONY: all test ctest pytest cli clrun itest clean

all: cli

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_core: tests/test_core.c $(IOP)/c2g_core.h | $(BUILD)
	$(CC) $(CFLAGS) -I$(IOP) -o $@ $< -lm

$(BUILD)/c2g_cli: c2g_cli.c $(IOP)/c2g_core.h | $(BUILD)
	$(CC) $(CFLAGS) -I$(IOP) $$(pkg-config --cflags libtiff-4) -o $@ $< $$(pkg-config --libs libtiff-4) -lm

cli: $(BUILD)/c2g_cli

$(BUILD)/c2g_clrun: cltest/c2g_clrun.c $(IOP)/c2g_core.h $(KERNELS)/c2g.cl | $(BUILD)
	$(CC) $(CFLAGS) -Wno-deprecated-declarations -I$(IOP) -DC2G_KERNEL_DIR='"$(KERNELS)"' -o $@ $< -lOpenCL -lm

clrun: $(BUILD)/c2g_clrun

ctest: $(BUILD)/test_core
	./$(BUILD)/test_core

pytest: $(if $(wildcard c2g_cli.c),cli)
	$(PY) -m unittest discover -s tests -p 'test_*.py' -v

test: ctest pytest

itest: cli clrun
	$(PY) -m unittest discover -s itests -p 'itest_*.py' -v

clean:
	rm -rf $(BUILD)
