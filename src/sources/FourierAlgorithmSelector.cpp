#include "libgsp/spectral/detail/FourierAlgorithmSelector.h"

#include <stdexcept>
#include <string>

#include "libgsp/spectral/detail/BandFrameFourier.h"
#include "libgsp/spectral/detail/ShiftInvertFourier.h"
#include "libgsp/spectral/detail/SpectrumProbe.h"

namespace gsp::detail {

FourierAlgorithmSelector::Choice FourierAlgorithmSelector::select(SpRow M) const {
    const Eigen::Index n = M.rows();
    if (n < FourierConfig::minIterativeSize)
        throw std::invalid_argument("SparseGraphFourier: the part of the matrix handled by the iterative algorithm has fewer than " +
                                    std::to_string(FourierConfig::minIterativeSize) + " rows; raise the exact piece size (setExactPieceSize) or use the dense graph Fourier transform");
    M.makeCompressed();
    const SpectrumProbe probe(M);
    const SpectrumProbe::Interval spectrum = probe.interval(SpectrumProbe::gershgorin(M), psd_, config_.seed);

    if (config_.method == FourierMethod::Band) {
        FourierAlgorithmReport report;
        report.spectrum = {psd_, spectrum.lo, spectrum.hi};
        report.reason = "method forced to Band";
        return bandOn(std::move(M), report);
    }
    auto exact = std::make_unique<ShiftInvertFourier>(std::move(M), config_, psd_, spectrum);
    if (exact->decide() == FourierMethod::ShiftInvert) {
        FourierAlgorithmReport report = exact->report();
        return {std::move(exact), std::move(report)};
    }
    const FourierAlgorithmReport report = exact->report();  // why the exact algorithm was refused: fill, windows, time model
    return bandOn(exact->releaseMatrix(), report);
}

FourierAlgorithmSelector::Choice FourierAlgorithmSelector::bandOn(SpRow M, const FourierAlgorithmReport& report) const {
    const auto matrix = std::make_shared<const SpRow>(std::move(M));
    const double nnz = static_cast<double>(matrix->nonZeros());
    auto matvec = [matrix](const gsp::densevector_t<double>& v, gsp::densevector_t<double>& y) { y.noalias() = (*matrix) * v; };
    auto band = std::make_unique<BandFrameFourier>(matrix->rows(), matvec, report.spectrum.lo, report.spectrum.hi, nnz, config_, report);
    FourierAlgorithmReport chosen = band->report();
    return {std::move(band), std::move(chosen)};
}

}  // namespace gsp::detail
