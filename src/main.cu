#include <algorithm>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <stdio.h>
#include <string>
#include <vector>

// NOTE(dg): Include everything and build as one unit to avoid linker issues
#include "common.h"
#include "common.cuh"


struct BenchResult {
    float min_ms = 0.0f;
    float max_ms = 0.0f;
    float avg_ms = 0.0f;
    float median_ms = 0.0f;
    bool passed = false;
};

struct GpuTimer {
    cudaEvent_t start, end;
    GpuTimer() {CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&end));}
    ~GpuTimer() {cudaEventDestroy(start); cudaEventDestroy(end);}
    void start_timer() {CUDA_CHECK(cudaEventRecord(start));}
    float stop_timer() {
        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        return ms;
    }
};

template <typename ResetFn, typename RunFn>
BenchResult benchmark_gpu(ResetFn reset, RunFn run_iters)
{
    static_assert(BENCHMARK_RUNS > 0);
    static_assert(WARMUP_RUNS >= 0);

    // Untimed warmup runs.
    for (int r = 0; r < WARMUP_RUNS; ++r)
    {
        reset();
        run_iters();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    BenchResult result;
    GpuTimer timer;

    std::vector<float> timings;
    timings.reserve(BENCHMARK_RUNS);

    float total = 0.0f;

    // Timed benchmark runs.
    for (int r = 0; r < BENCHMARK_RUNS; ++r)
    {
        reset();

        timer.start_timer();
        run_iters();
        float ms = timer.stop_timer();

        timings.push_back(ms);
        total += ms;
    }

    // Calculate statistics.
    std::sort(timings.begin(), timings.end());

    result.min_ms = timings.front();
    result.max_ms = timings.back();
    result.avg_ms = total / BENCHMARK_RUNS;

    const size_t mid = timings.size() / 2;

    if (timings.size() % 2 == 0)
        result.median_ms = (timings[mid - 1] + timings[mid]) / 2.0f;
    else
        result.median_ms = timings[mid];

    return result;
}

void print_bench_result(const BenchResult& res, int iters)
{
    printf("\n");
    printf("========== BENCHMARK RESULTS ==========\n");
    printf("  RL iterations:    %d\n", iters);
    printf("  Warmup runs:      %d\n", WARMUP_RUNS);
    printf("  Benchmark runs:   %d\n", BENCHMARK_RUNS);
    printf("---------------------------------------\n");
    printf("  %-10s %11s %12s\n", "Metric", "Total (ms)", "Per iter (ms)");
    printf("---------------------------------------\n");
    printf("  %-10s %11.4f %12.4f\n", "Min", res.min_ms, res.min_ms / iters);
    printf("  %-10s %11.4f %12.4f\n", "Max", res.max_ms, res.max_ms / iters);
    printf("  %-10s %11.4f %12.4f\n", "Mean", res.avg_ms, res.avg_ms / iters);
    printf("  %-10s %11.4f %12.4f\n", "Median", res.median_ms, res.median_ms / iters);
    printf("=======================================\n\n");
}

#include "ref.cpp"
#include "verify.cpp"
#include "image.cpp"
#include "baseline.cu"
#include "optimized.cu"



bool validate_psf(Array2D& psf, int width, int height)
{
    if (psf.w > width || psf.h > height) {
        printf("[ERROR] PSF must be smaller than source image.\n");
        return false;
    }

    if (psf.w <= 0 || psf.h <= 0 || psf.w % 2 == 0 || psf.h % 2 == 0) {
        printf("[ERROR] Invalid PSF dimensions");
        return false;
    }

    return true;
}

bool run_unit_test(
    const std::string& unit_path, 
    const double* out,
    int width, 
    int height
) {
    Array2D unit_ref = parse_array_2D(unit_path);

    if (unit_ref.w != width && unit_ref.h != height) {
        printf("Supplied reference dimensions do not match source.\n");
        return false;
    }

    double relerr = verify_rl<double>(out, unit_ref.pixels.data(), width * height);

    const char* result = relerr < MAX_TOL ? "PASSED" : "FAILED";
    printf("[DEBUG] VERIFY UNIT %s | diff: %f, tol: %f\n", result, relerr, MAX_TOL);

    return relerr < MAX_TOL;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.pgm kernel.psf --iters <iters> --unit <ref.pgm>\n", argv[0]);
        return 1;
    }

    Array2D image = load_pgm(argv[1]);
    int width = image.w, height = image.h;
    std::string stem = std::filesystem::path{argv[1]}.stem().string();

    Array2D psf = parse_array_2D(argv[2]);
    if (!validate_psf(psf, width, height)) return 1;

    int iters = 30;
    if (argc > 3 && strcmp(argv[3], "--iters") == 0) {
        iters = std::stoi(argv[4]);
    }

    std::vector<double> ref(std::size_t(width) * height);

    printf("[INFO] Parameters:\n\tImage Size: (%d, %d), PSF size: (%d, %d), Iters: %d\n", 
           width, height, psf.w, psf.h, iters);

    richardson_lucy_deconv_cpu(
        image.pixels.data(), 
        psf.pixels.data(), 
        psf.pixels.data(), // TODO: Add explicit flip fn
        ref.data(), 
        width,
        height,
        psf.w,
        psf.h,
        iters
    );

    if (argc > 5 && strcmp(argv[5], "--unit") == 0)
        if (!run_unit_test(argv[6], ref.data(), width, height)) return 1;

    printf("[INFO] Baseline kernel:\n");

    run_baseline(image, psf, ref.data(), iters);
    
    printf("[INFO] Optimized kernel:\n");
    run_optimized(image, psf, ref.data(), iters);

    // NOTE: Still saves CPU image

    // auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");
    //
    // save_pgm(out_path.string(), width, height, ref, image.maxval);
    //
    // printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
