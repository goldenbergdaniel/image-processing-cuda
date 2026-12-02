#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

std::vector<float> gaussian_iso(int size, float sigma)
{
    if (size <= 0 || size % 2 == 0) 
        throw std::invalid_argument("size must be odd and positive");
    if (sigma <= 0.0f) 
        throw std::invalid_argument("sigma must be positive");

    int n = size * size;
    int half = size / 2;
    float inv_two_sigma_sq = -0.5f / (sigma * sigma);

    // use separate 1d gaussian kernels, which is faster than a 2d computation
    std::vector<float> psf1d;
    psf1d.reserve(size);
    for (int i = -half; i < half + 1; ++i)
    {
        psf1d.push_back(std::exp(i * i * inv_two_sigma_sq));
    }

    // normalize the 1d kernel
    double sum = std::accumulate(psf1d.begin(), psf1d.end(), 0.0);
    for (auto& el : psf1d)
    {
        el *= (1 / sum);
    }

    // compute 2d kernel from 1d components; already normalized
    std::vector<float> psf;
    psf.reserve(n);
    for (int i = 0; i < size; ++i)
    {
        for (int j = 0; j < size; ++j)
        {
            psf.push_back(psf1d[i] * psf1d[j]);        
        }
    }

    return psf;
}
