#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "common.h"

Image load_pgm(const std::string& path) 
{
    std::ifstream file(path, std::ios::binary);
    std::string format;

    int width = 0, height = 0, maxval = 0;

    // Parse and validate the text header.
    if (!(file >> format >> width >> height >> maxval)) {
        throw std::runtime_error("Failed to parse PGM header: " + path);
    }

    if (format != "P5" || maxval != 255 || width <= 0 || height <= 0) {
        throw std::runtime_error("Invalid PGM image metadata: " + path);
    }

    // Consume exactly the converter's header newline.
    // All subsequent bytes are pixel values, even if they look like whitespace.
    char separator;
    if (!file.get(separator) || separator != '\n') {
        throw std::runtime_error("Expected newline after PGM header");
    }

    std::vector<std::uint8_t> pixels_u(std::size_t(width) * height);

    file.read(
        reinterpret_cast<char*>(pixels_u.data()),
        static_cast<std::streamsize>(pixels_u.size())
    );

    if (file.fail()) {
        throw std::runtime_error("Incomplete pixel data: " + path);
    }
    
    std::vector<float> pixels_f;
    pixels_f.reserve(std::size_t(width) * height);

    float maxval_f = static_cast<float>(maxval);

    // Normalize to [0, 1] range
    for (std::uint8_t pixel : pixels_u) {
        pixels_f.push_back(static_cast<float>(pixel) / maxval_f);
    }
    
    return Image{width, height, maxval_f, std::move(pixels_f)};
}

void save_pgm(
    const std::string& path,
    int width, int height,
    const std::vector<float>& pixels,
    const float maxval
) {
    if (width <= 0 || height <= 0 || pixels.size() != std::size_t(width) * height) {
        throw std::runtime_error("Invalid output dimensions or buffer");
    }

    std::ofstream file(path, std::ios::binary);

    std::vector<std::uint8_t> out_pixels;
    out_pixels.reserve(std::size_t(width) * height);

    int maxval_i = static_cast<int>(maxval);

    for (float pixel : pixels) {
        float clamped = std::clamp(pixel, 0.0f, 1.0f);
        out_pixels.push_back(static_cast<std::uint8_t>(std::lround(clamped * maxval)));
    }

    // Write the text header followed immediately by the binary pixels.
    file << "P5\n" << width << ' ' << height << '\n' << maxval_i << '\n';
    file.write(
        reinterpret_cast<const char*>(out_pixels.data()),
        static_cast<std::streamsize>(out_pixels.size())
    );

    file.close();
    if (!file) {
        throw std::runtime_error("Cannot write image: " + path);
    }
}
