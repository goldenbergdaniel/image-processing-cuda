#include "common.h"

__global__ void rl_deconv_gpu_naive(
    const float* __restrict__ image,
    const float* __restrict__ psf,
    const float* __restrict__ psf_flipped,
    float* __restrict__ out,
    int width, int height, int k_width, int k_height, int iterations,
    Boundary boundary = Boundary::ZERO
) {
    // Implement
    return;
}
