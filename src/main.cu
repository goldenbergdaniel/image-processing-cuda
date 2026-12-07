#include <algorithm>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <stdio.h>
#include <string>
#include <vector>
#include <string_view>
#include "common.h"

// Keep CPU ref double precision
void richardson_lucy_deconv_cpu(
    const double* __restrict__ image,
    const double* __restrict__ psf,
    const double* __restrict__ psf_flipped,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height, int iters
)
{
    const size_t n = static_cast<size_t>(width) * height;

    std::vector<double> est_in(image, image + n); 
    std::vector<double> est_out(n);
    std::vector<double> scratch_a(n); // reblurred + ratio
    std::vector<double> scratch_b(n); // ratio * psf_flipped

    double* est_curr = est_in.data();
    double* est_next = est_out.data();

    for (int iter = 0; iter < iters; ++iter) {
        // Step 1: reblurred = est_curr * psf
        convolve_2d_cpu(est_curr, psf, scratch_a.data(), width, height, 
                        k_width, k_height);

        // Step 2: ratio = observed / (reblurred + eps)  
        for (size_t i = 0; i < n; ++i) {
            scratch_a[i] = image[i] / (scratch_a[i] + EPS);
        }

        // Step 3: correction = ratio * psf_flipped
        convolve_2d_cpu(scratch_a.data(), psf_flipped, scratch_b.data(),
                        width, height, k_width, k_height);

        // Step 4: est_next = est_curr * correction
        for (size_t i = 0; i < n; ++i) {
            est_next[i] = est_curr[i] * scratch_b[i];
        }

        std::swap(est_curr, est_next);
    }

    std::copy_n(est_curr, n, out);
}

static inline bool validate_psf(Array2D& psf, int width, int height)
{
    if (psf.w > width || psf.h > height) {
        printf("[ERROR]: PSF must be smaller than source image.\n");
        return false;
    }

    if (psf.w <= 0 || psf.h <= 0 || psf.w % 2 == 0 || psf.h % 2 == 0) {
        printf("[ERROR]: Invalid PSF dimensions");
        return false;
    }

    return true;
}

static inline bool run_unit_test(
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
    printf("[DEBUG] VERIFY %s | diff: %f, tol: %f\n", result, relerr, MAX_TOL);

    return relerr < MAX_TOL;
}

void run_kernels(const Array2D& in, const Array2D& psf, const double* ref, int iters)
{
    size_t img_bytes = in.pixels.size() * sizeof(float);
    size_t psf_bytes = psf.pixels.size() * sizeof(float);

    float *in_d, *out_d, *psf_d;

    std::vector<float> got(img_bytes);

    CUDA_CHECK(cudaMalloc(&in_d, img_bytes));
    CUDA_CHECK(cudaMalloc(&out_d, img_bytes));
    CUDA_CHECK(cudaMalloc(&psf_d, psf_bytes));

    CUDA_CHECK(cudaMemcpy(in_d, in.pixels.data(), img_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(psf_d, psf.pixels.data(), psf_bytes, cudaMemcpyHostToDevice));
    
    //... call kernels
    
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(got.data(), out_d, img_bytes, cudaMemcpyDeviceToHost));

    double relerr = verify_rl(got.data(), ref, in.pixels.size());

    const char* result = relerr < MAX_TOL ? "PASSED" : "FAILED";
    printf("[DEBUG] VERIFY %s | diff: %f, tol: %f\n", result, relerr, MAX_TOL);

    CUDA_CHECK(cudaFree(in_d)); 
    CUDA_CHECK(cudaFree(out_d)); 
    CUDA_CHECK(cudaFree(psf_d)); 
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

    std::vector<double> out(std::size_t(width) * height);

    printf("[INFO] Parameters:\n\tImage Size: (%d, %d), PSF size: (%d, %d), Iters: %d\n", 
           width, height, psf.w, psf.h, iters);

    richardson_lucy_deconv_cpu(
        image.pixels.data(), 
        psf.pixels.data(), 
        psf.pixels.data(), // TODO: Add explicit flip fn
        out.data(), 
        width,
        height,
        psf.w,
        psf.h,
        iters
    );

    if (argc > 5 && strcmp(argv[5], "--unit") == 0)
        if (!run_unit_test(argv[6], out.data(), width, height)) return 1;

    auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");

    save_pgm(out_path.string(), width, height, out, image.maxval);

    printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
