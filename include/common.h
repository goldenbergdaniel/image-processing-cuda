#ifndef CUDA_IMG_PROC_IMAGE_H
#define CUDA_IMG_PROC_IMAGE_H

#include <cstdint>
#include <string>
#include <vector>

struct Image {
    int w, h;
    float maxval;
    std::vector<float> pixels;
};

struct Kernel {
    int kw, kh;
    std::vector<float> data;
};

enum class BoundaryMode {
    ZERO,
    REPLICATE,
    REFLECT
};

Image load_pgm(const std::string& path);

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<float>& pixels,
    const float maxval
);

void gaussian_iso(int size, float sigma, float* out);

void convolve_2d_cpu(
    const float* __restrict__ in,
    const float* __restrict__ psf,
    float* __restrict__ out,
    int width, int height, int k_width, int k_height,
    BoundaryMode mode = BoundaryMode::ZERO
);

#endif
