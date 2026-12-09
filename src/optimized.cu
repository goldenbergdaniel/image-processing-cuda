#include <cuda_runtime.h>
#include "common.h"
#include "common.cuh"

#define MAX_PSF_ELEMS 8192
__constant__ float c_psf[MAX_PSF_ELEMS];
__constant__ float c_psf_flipped[MAX_PSF_ELEMS];

__device__ __forceinline__ float convolve_pixel_2d_opt(
    const float* __restrict__ in,
    const float* __restrict__ psf,
    int x, int y, int width, int height, int k_width, int k_height
) {
    const int pad_top = k_height / 2;
    const int pad_left = k_width / 2;

    float sum = 0.0f;
    for (int ky = 0; ky < k_height; ++ky)
    {
        int in_y = remap_reflect(y + ky - pad_top, height);
        int f_ky = k_height - ky - 1;
        for (int kx = 0; kx < k_width; ++kx)
        {
            int in_x = remap_reflect(x + kx - pad_left, width);
            int f_kx = k_width - kx - 1;
            sum += in[in_y * width + in_x] * c_psf[f_ky * k_width + f_kx];
        }
    }

    return sum;
}

__global__ void forward_conv_divide_opt(
    const float* __restrict__ est,
    const float* __restrict__ obs,
    float* __restrict__ ratio,
    int width, int height, int k_width, int k_height
) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= height || col >= width) return;
    
    float sum = convolve_pixel_2d_opt(est, c_psf, col, row, width, height, k_width, k_height);
    int i = row * width + col;
    ratio[i] = obs[i] / (sum + EPS);
}

__global__ void correlate_mult_opt(
    const float* __restrict__ ratio,
    float* __restrict__ est,
    int width, int height, int k_width, int k_height
) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= height || col >= width) return;
    
    float sum = convolve_pixel_2d_opt(ratio, c_psf_flipped, col, row, width, height, k_width, k_height);
    est[row * width + col] *= sum;
}

void run_optimized(const Array2D& in, const Array2D& psf, const double* ref, int iters)
{
    const size_t n = in.pixels.size();
    const size_t k = psf.pixels.size();

    if (k > MAX_PSF_ELEMS)
    {
        printf("[ERROR]: PSF too large for constant memory!\n");
        return;
    }

    size_t img_size = n * sizeof(float);
    size_t psf_size = k * sizeof(float);

    float *obs_d, *est_d, *scratch_d;

    dim3 numThreadsPerBlock(32, 32); // TODO -- allow config
    dim3 numBlocks(
        (in.w + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x,
        (in.h + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y
    );

    std::vector<float> got(n);
    std::vector<float> in_data_f(n);
    std::vector<float> psf_data_f(k);

    for (size_t i = 0; i < n; ++i)
    {
        in_data_f[i] = static_cast<float>(in.pixels[i]);
    }

    for (size_t i = 0; i < k; ++i)
    {
        psf_data_f[i] = static_cast<float>(psf.pixels[i]);
    }

    CUDA_CHECK(cudaMalloc(&obs_d, img_size));
    CUDA_CHECK(cudaMalloc(&est_d, img_size));
    CUDA_CHECK(cudaMalloc(&scratch_d, img_size));

    CUDA_CHECK(cudaMemcpy(obs_d, in_data_f.data(), img_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(est_d, in_data_f.data(), img_size, cudaMemcpyHostToDevice));

    cudaMemcpyToSymbol(c_psf, psf_data_f.data(), psf_size);

    // 180° rotation of the kernel (reverse the array) for the back-projection
    std::vector<float> psf_flipped_f(psf_data_f.rbegin(), psf_data_f.rend());
    cudaMemcpyToSymbol(c_psf_flipped, psf_flipped_f.data(), psf_size);

    BenchResult bench = benchmark_gpu(
        [&] {   // reset: restore the starting estimate (not timed)
            CUDA_CHECK(cudaMemcpy(est_d, obs_d, img_size, cudaMemcpyDeviceToDevice));
        },
        [&] {   // time the RL iteration loop
            for (int i = 0; i < iters; ++i)
            {
                forward_conv_divide_opt<<<numBlocks, numThreadsPerBlock>>>
                    (est_d, obs_d, scratch_d, in.w, in.h, psf.w, psf.h);
                CUDA_CHECK(cudaGetLastError());

                correlate_mult_opt<<<numBlocks, numThreadsPerBlock>>>
                    (scratch_d, est_d, in.w, in.h, psf.w, psf.h);
                CUDA_CHECK(cudaGetLastError());
            }
        });
    print_bench_result(bench, iters);

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(got.data(), est_d, img_size, cudaMemcpyDeviceToHost));

    double relerr = verify_rl(got.data(), ref, n);

    const char* result = relerr < MAX_TOL ? "PASSED" : "FAILED";
    printf("[DEBUG] VERIFY %s | diff: %f, tol: %f\n", result, relerr, MAX_TOL);

    CUDA_CHECK(cudaFree(obs_d)); 
    CUDA_CHECK(cudaFree(est_d)); 
    CUDA_CHECK(cudaFree(scratch_d)); 
}
