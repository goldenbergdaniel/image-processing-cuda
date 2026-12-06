#include "common.h"

using ReadFunction = double(*)(
    const double* __restrict__,
    int in_y, int in_x, int width, int height
);

static double zero_padding(
    const double* __restrict__ in,
    int in_y, int in_x, int width, int height
) {
    if (in_y < 0 || in_x < 0 || in_y >= height || in_x >= width) {
        return 0.0f;
    }
    return in[in_y * width + in_x];
}

static double reflect_padding(
    const double* __restrict__ in,
    int in_y, int in_x, int width, int height
) {
    if (in_x < 0)        in_x = -in_x - 1;   // -1 -> 0, -2 -> 1, ...
    if (in_y < 0)        in_y = -in_y - 1;
    if (in_x >= width)   in_x = 2 * width - 1 - in_x;   // N -> N - 1, N + 1 -> N - 2, ...
    if (in_y >= height)  in_y = 2 * height - 1 - in_y;

    return in[in_y * width + in_x];
}

void convolve_2d_cpu(
    const double* __restrict__ in,
    const double* __restrict__ psf,
    double* __restrict__ out,
    int width, int height, int k_width, int k_height,
    Boundary boundary
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;

    ReadFunction read_padded;
    if (boundary == Boundary::REFLECT) {
        read_padded = &reflect_padding;
    } else {
        read_padded = &zero_padding;
    }
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            double sum = 0.0f;
            for (int ky{0}; ky < k_height; ++ky) {
                for (int kx{0}; kx < k_width; ++kx)
                {
                    int in_y = y + ky - pad_top;
                    int in_x = x + kx - pad_left;
                    int f_ky = k_height - ky - 1;
                    int f_kx = k_width - kx - 1;
                    sum += read_padded(in, in_y, in_x, width, height)
                        * psf[f_ky * k_width + f_kx];
                }
            }
            out[y * width + x] = sum;
        }
    }
}
