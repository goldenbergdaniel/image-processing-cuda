#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <stdio.h>
#include <string>
#include <vector>
#include <string_view>
#include "common.h"

Kernel parse_psf(int argc, char** argv) 
{
    int type_arg_idx{2};
    std::string_view type{argv[type_arg_idx]};

    if (type == "gaussian_iso") {
        if (argc < 5)
            throw std::runtime_error("Expected 'gaussian_iso <size> <sigma>'");

        int size = std::stoi(argv[type_arg_idx + 1]);
        float sigma = std::stof(argv[type_arg_idx + 2]);

        if (size <= 0 || size % 2 == 0 || sigma <= 0.0)
            throw std::runtime_error("Kernel size or sigma is invalid.");

        std::vector<float> psf(std::size_t(size) * size);
        gaussian_iso(size, sigma, psf.data());

        printf("[INFO] Parsed PSF kernel size %d, sigma %0.2f\n", size, sigma);

        return Kernel{size, size, std::move(psf)};
    }

    throw std::runtime_error("Expected <psf_type> to be one of ['gaussian_iso']");
}

void richardson_lucy_deconv_cpu(
    const float* __restrict__ image,
    const float* __restrict__ psf,
    const float* __restrict__ psf_flipped,
    float* __restrict__ out,
    int width, int height, int k_width, int k_height,
    BoundaryMode mode = BoundaryMode::ZERO,
    int iterations = 15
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

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.pgm <psf_type> <params...>\n", argv[0]);
        return 1;
    }

    std::string filename{argv[1]};
    Kernel psf = parse_psf(argc, argv);

    Image image = load_pgm(argv[1]);
    int width = image.w, height = image.h;
    std::size_t bytes = image.pixels.size() * sizeof(float);

    printf("[INFO] Loaded image: %dpx%dp, %luB\n", width, height, bytes);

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
        50
    );

    std::string stem = std::filesystem::path{filename}.stem().string();
    auto out_path = std::filesystem::path("data") / (stem + "_deconvolved.pgm");

    save_pgm(out_path.string(), width, height, out, image.maxval);

    printf("[INFO] Output saved at: %s\n", out_path.string().c_str());

    return 0;
}
