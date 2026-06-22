CUBQL_ROOT := ./external/cubql
NVCC       := nvcc
NVCCFLAGS  := -std=c++17 -arch=sm_120 -O3 \
              -I$(CUBQL_ROOT) -DCUBQL_GPU_BUILDER_IMPLEMENTATION
NVCCFLAGS_CUB := -std=c++17 -arch=sm_120 -O3
TARGETS    := bench_cubql bench_cub_radix validate_cubql

all: $(TARGETS)

bench_cubql: bench_cubql.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

validate_cubql: validate_cubql.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

bench_cub_radix: bench_cub_radix.cu
	$(NVCC) $(NVCCFLAGS_CUB) -o $@ $<

run: bench_cubql
	./bench_cubql

run-radix: bench_cub_radix
	./bench_cub_radix

clean:
	rm -f $(TARGETS)

.PHONY: all run run-radix clean
