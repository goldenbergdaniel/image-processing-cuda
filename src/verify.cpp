#include <cmath>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include "common.h"

template <typename T>
double verify_rl(const T* got, const double* ref, std::size_t size)
{
    double diff_sq_sum = 0.0;
    double ref_sq_sum = 0.0;

    for (std::size_t i = 0; i < size; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];

        if (!std::isfinite(g) || !std::isfinite(r)) {
            return std::numeric_limits<double>::infinity();
        }

        const double diff = g - r;
        diff_sq_sum += diff * diff;
        ref_sq_sum += r * r;
    }

    return (ref_sq_sum > 0.0)
        ? std::sqrt(diff_sq_sum / ref_sq_sum)
        : std::sqrt(diff_sq_sum);
}

bool run_unit_test(const std::string& ref_path, const double* out, int width, int height)
{
    Array2D unit_ref = parse_array_2D(ref_path);

    if (unit_ref.w != width && unit_ref.h != height) {
        fprintf(stderr, "Supplied reference has different dimensions than image file.\n");
        return false;
    }

    double diff = verify_rl<double>(out, unit_ref.pixels.data(), width * height);

    if (diff > MAX_TOL) {
        fprintf(stderr, "[DEBUG] Difference exceeded max tolerance:\n\tdiff: %f, tol: %f\n", diff, MAX_TOL);
        return false;
    } else {
        printf("[DEBUG] Max tolerance threshold passed:\n\tdiff: %f, tol: %f\n", diff, MAX_TOL);
    }

    return true;
}

template double verify_rl<float>(const float* got, const double* ref, std::size_t size);
template double verify_rl<double>(const double* got, const double* ref, std::size_t size);
