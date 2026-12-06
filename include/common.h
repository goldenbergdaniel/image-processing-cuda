#ifndef CUDA_IMG_PROC_IMAGE_H
#define CUDA_IMG_PROC_IMAGE_H

#include <cstdint>
#include <string>
#include <vector>

#define MAX_TOL 1e-4
#define EPS 1e-12

enum class Boundary {
    ZERO,
    REPLICATE,
    REFLECT
};

void convolve_2d_cpu(
    const double* __restrict__ in,
    const double* __restrict__ psf,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height,
    Boundary mode = Boundary::ZERO
);

template <typename T>
double verify_rl(const T* got, const double* ref, std::size_t size);

bool run_unit_test(const std::string& ref_path, const double* out, int width, int height);

struct Array2D {
    int w, h;
    double maxval;
    std::vector<double> pixels;
};

Array2D load_pgm(const std::string& path);

Array2D parse_array_2D(const std::string& path);

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<double>& pixels,
    const double maxval
);

#endif
