# sm_89 targets L4 GPU; requires CUDA 11.8 or newer.

NVCC ?= nvcc
ARCH ?= sm_89

# SRC_CU  = $(wildcard src/*.cu)
# SRC_CPP = $(wildcard src/*.cpp)
# HEADERS = $(wildcard include/*.h) $(wildcard src/*.cuh)

# NOTE(dg): Include everything and build as one unit to avoid linker issues
SRC_CU  = src/main.cu
SRC_CPP = 
HEADERS = 

NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -rdc=true -lineinfo -Iinclude

rl_deconv: $(SRC_CU) $(SRC_CPP) $(HEADERS)
	$(NVCC) $(NVFLAGS) -o $@ $(SRC_CU) $(SRC_CPP)

clean:
	rm -f rl_deconv

.PHONY: clean
