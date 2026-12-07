#include "common.h"

__host__ __device__ static inline int remap_reflect(
    int a, int dim
) {
    if (a < 0)    a = -a - 1;   // -1 -> 0, -2 -> 1, ...
    if (a >= dim) a = 2 * dim - 1 - a;   // N -> N - 1, N + 1 -> N - 2, ...
    return a;
}

__global__ void convolve_2d_gpu_naive(
    const double* __restrict__ in,
    const double* __restrict__ psf,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;

    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= height || col >= width) return;
    
    double sum = 0.0f;
    for (int ky{0}; ky < k_height; ++ky) {
        int in_y = remap_reflect(row + ky - pad_top, height);
        int f_ky = k_height - ky - 1;
        for (int kx{0}; kx < k_width; ++kx)
        {
            int in_x = remap_reflect(col + kx - pad_left, width);
            int f_kx = k_width - kx - 1;
            sum += in[in_y * width + in_x] * psf[f_ky * k_width + f_kx];
        }
    }
    out[row * width + col] = sum;
}

void convolve_2d_cpu(
    const double* __restrict__ in,
    const double* __restrict__ psf,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            double sum = 0.0f;
            for (int ky{0}; ky < k_height; ++ky) {
                int in_y = remap_reflect(y + ky - pad_top, height);
                int f_ky = k_height - ky - 1;
                for (int kx{0}; kx < k_width; ++kx)
                {
                    int in_x = remap_reflect(x + kx - pad_left, width);
                    int f_kx = k_width - kx - 1;
                    sum += in[in_y * width + in_x] * psf[f_ky * k_width + f_kx];
                }
            }
            out[y * width + x] = sum;
        }
    }
}
