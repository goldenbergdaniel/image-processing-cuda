#include <cmath>
#include <stdexcept>
#include <stdio.h>
#include <string>
#include <vector>
#include "common.h"

std::vector<float> parse_psf(int argc, char** argv) 
{
    int type_arg_idx{2};
    std::string_view type{argv[type_arg_idx]};

    if (type == "gaussian_iso")
    {
        if (argc < 5)
            throw std::runtime_error("Expected 'gaussian_iso <size> <sigma>'");

        int size = std::stoi(argv[type_arg_idx + 1]);
        float sigma = std::stof(argv[type_arg_idx + 2]);

        if (size <= 0 || size % 2 == 0 || sigma <= 0.0)
            throw std::runtime_error("Kernel size or sigma is invalid.");

        return gaussian_iso(size, sigma);
    }

    throw std::runtime_error("Expected <psf_type> to be one of ['gaussian_iso']");
}

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        fprintf(stderr, "Usage: %s input.pgm <psf_type> <params...>\n", argv[0]);
        return 1;
    }

    try 
    {
        std::string filename{argv[1]};
        std::vector<float> psf = parse_psf(argc, argv);

        Image image = load_pgm(argv[1]);
        int width = image.w, height = image.h;
        std::size_t bytes = image.pixels.size();

        printf("%d, %d, %lu\n", width, height, bytes);
    } 
    catch (const std::exception& error) 
    {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }

    return 0;
}
