#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdio.h>
#include <string>
#include <vector>
#include <string_view>
#include "common.h"

void richardson_lucy_deconv_cpu(
    const float* __restrict__ image,
    const float* __restrict__ psf,
    const float* __restrict__ psf_flipped,
    float* __restrict__ out,
    int width, int height, int k_width, int k_height,
    BoundaryMode mode = BoundaryMode::ZERO,
    int iterations = 30
)
{
    const size_t n = static_cast<size_t>(width) * height;

    std::vector<float> est_in(image, image + n); 
    std::vector<float> est_out(n);
    std::vector<float> scratch_a(n); // reblurred + ratio
    std::vector<float> scratch_b(n); // ratio * psf_flipped

    float* est_curr = est_in.data();
    float* est_next = est_out.data();

    for (int iter = 0; iter < iterations; ++iter) {
        // Step 1: reblurred = est_curr * psf
        convolve_2d_cpu(est_curr, psf, scratch_a.data(), width, height, k_width, k_height, mode);

        // Step 2: ratio = observed / (reblurred + eps)  
        for (size_t i = 0; i < n; ++i) {
            scratch_a[i] = image[i] / (scratch_a[i] + 1e-5f);
        }

        // Step 3: correction = ratio * psf_flipped
        convolve_2d_cpu(scratch_a.data(), psf_flipped, scratch_b.data(),
                        width, height, k_width, k_height, mode);

        // Step 4: est_next = est_curr * correction
        for (size_t i = 0; i < n; ++i) {
            est_next[i] = est_curr[i] * scratch_b[i];
        }

        std::swap(est_curr, est_next);
    }

    std::copy_n(est_curr, n, out);
}

Kernel parse_psf(const std::string& path)
{
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open PSF: " + path);
    }

    int kw = 0, kh = 0;
    if (!(file >> kw >> kh) || kw <= 0 || kh <= 0 || kw % 2 == 0 || kh % 2 == 0) {
        throw std::runtime_error("Invalid PSF dimensions: " + path);
    }

    std::vector<float> data(static_cast<std::size_t>(kw) * kh);
    for (float& v : data) {
        if (!(file >> v)) {
            throw std::runtime_error("Unexpected EOF or bad float in: " + path);
        }
    }

    return Kernel{kw, kh, std::move(data)};
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.pgm kernel.psf\n", argv[0]);
        return 1;
    }

    Image image = load_pgm(argv[1]);
    int width = image.w, height = image.h;
    std::string stem = std::filesystem::path{argv[1]}.stem().string();

    printf("[INFO] Loaded image: %dp x %dp\n", width, height);

    Kernel psf = parse_psf(argv[2]);

    printf("[INFO] Loaded PSF\n");

    int num_iterations = 30;
    if (argc > 3 && strcmp(argv[3], "--num-iters") == 0) {
        num_iterations = std::stoi(argv[4]);
    }

    std::vector<float> out(std::size_t(width) * height);

    richardson_lucy_deconv_cpu(
        image.pixels.data(), 
        psf.data.data(), 
        psf.data.data(), // TODO: Add explicit flip fn
        out.data(), 
        width,
        height,
        psf.kw,
        psf.kh,
        BoundaryMode::ZERO,
        num_iterations
    );

    auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");

    save_pgm(out_path.string(), width, height, out, image.maxval);

    printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
