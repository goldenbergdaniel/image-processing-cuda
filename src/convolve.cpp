#include "common.h"

static inline float read_padded(
    const float* __restrict__ in,
    int in_y, int in_x, int width, int height,
    BoundaryMode fill
) {
    if (fill == BoundaryMode::ZERO) {
        if (in_y < 0 || in_x < 0 || in_y >= height || in_x >= width) {
            return 0.0f;
        }
        return in[in_y * width + in_x];
    }

    return -1.0f;
}

void convolve_2d_cpu(
    const float* __restrict__ in,
    const float* __restrict__ psf,
    float* __restrict__ out,
    int width, int height, int k_width, int k_height,
    BoundaryMode mode
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky{0}; ky < k_height; ++ky) {
                for (int kx{0}; kx < k_width; ++kx)
                {
                    int in_y = y + ky - pad_top;
                    int in_x = x + kx - pad_left;
                    int f_ky = k_height - ky - 1;
                    int f_kx = k_width - kx - 1;
                    sum += read_padded(in, in_y, in_x, width, height, mode)
                        * psf[f_ky * k_width + f_kx];
                }
            }
            out[y * width + x] = sum;
        }
    }
}
