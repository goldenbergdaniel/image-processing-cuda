#ifndef CUDA_IMG_PROC_IMAGE_H
#define CUDA_IMG_PROC_IMAGE_H

#include <cstdint>
#include <string>
#include <vector>

struct Image 
{
    int w, h;
    std::vector<uint8_t> pixels;
};

Image load_pgm(const std::string& path);

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<uint8_t>& pixels
);

std::vector<float> gaussian_iso(int size, float sigma);

#endif
