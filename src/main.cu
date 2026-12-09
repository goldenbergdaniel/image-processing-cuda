#include <cassert>
#include <cstring>
#include <filesystem>
#include <stdio.h>
#include <string>
#include <vector>
#include <chrono>

// NOTE(dg): Include everything and build as one unit to avoid linker issues
#include "common.h"
#include "common.cuh"


struct BenchResult {
    float min_ms = 0.0f;
    float avg_ms = 0.0f;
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
BenchResult benchmark_gpu(ResetFn reset, RunFn run_iters) {
    reset();
    run_iters();
    CUDA_CHECK(cudaDeviceSynchronize());

    BenchResult result;
    GpuTimer timer;
    float total = 0.0f;
    result.min_ms = 1e30f;
    for (int r = 0; r < BENCHMARK_RUNS; ++r) {
        reset();
        timer.start_timer();
        run_iters();
        float ms = timer.stop_timer();
        total += ms;
        if (ms < result.min_ms) result.min_ms = ms;

    }
    result.avg_ms = total / BENCHMARK_RUNS;
    return result;
}

void print_bench_result(BenchResult& res, int iters) {
    printf("[DEBUG] BENCHMARK RESULT: %d iters, min: %f ms, avg: %f ms\n", iters, res.min_ms, res.avg_ms);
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
