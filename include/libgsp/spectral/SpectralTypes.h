//
// Created by mohammad on 1/11/26.
//

#ifndef LIBGSP_SPECTRALTYPES_H
#define LIBGSP_SPECTRALTYPES_H
#pragma once

namespace gsp {

enum class ShiftType {
    Weights,
    Laplacian,
    NormalizedWeights,
    NormalizedLaplacian
};


enum class FourierMethod {
    Auto,         ///< decide in init() from the factor fill-in and a time model
    ShiftInvert,  ///< force the exact method (init() throws if the factor would not fit the memory rule)
    Band          ///< force the approximate band frame
};

}

#endif //LIBGSP_SPECTRALTYPES_H
