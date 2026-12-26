#pragma once
#include "libgsp/spectral/SpectralTypes.h"

#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gsp_py {

inline std::string normalized_name(std::string_view name) {
    std::string out;
    for (char c : name) out += (c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline gsp::ShiftType shift_from_name(std::string_view name) {
    const std::string n = normalized_name(name);
    if (n == "weights") return gsp::ShiftType::Weights;
    if (n == "laplacian") return gsp::ShiftType::Laplacian;
    if (n == "normalized_weights") return gsp::ShiftType::NormalizedWeights;
    if (n == "normalized_laplacian") return gsp::ShiftType::NormalizedLaplacian;
    throw std::invalid_argument("unknown shift \"" + std::string(name) + "\": use weights, laplacian, normalized_weights or normalized_laplacian");
}

}  // namespace gsp_py
