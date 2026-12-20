#include "libgsp/spectral/detail/EngineSelector.h"

#include <stdexcept>
#include <string>

#include "libgsp/spectral/detail/BandEngine.h"
#include "libgsp/spectral/detail/ShiftInvertEngine.h"
#include "libgsp/spectral/detail/SpectrumProbe.h"

namespace gsp::detail {

std::unique_ptr<SpectralEngine> EngineSelector::select(SpRow M) const {
    const Eigen::Index n = M.rows();
    if (n < FourierConfig::minEngineSize)
        throw std::invalid_argument("SparseGraphFourier: the part of the matrix handled by the iterative engine has fewer than " +
                                    std::to_string(FourierConfig::minEngineSize) + " rows; raise the exact piece size (setExactPieceSize) or use the dense graph Fourier transform");
    M.makeCompressed();
    const SpectrumProbe probe(M);
    const SpectrumProbe::Interval spectrum = probe.interval(SpectrumProbe::gershgorin(M), psd_, config_.seed);

    if (config_.method == FourierMethod::Band) {
        FourierInfoData report;
        report.n = n;
        report.psd = psd_;
        report.lo = spectrum.lo;
        report.hi = spectrum.hi;
        report.reason = "method forced to Band";
        return bandOn(std::move(M), report);
    }
    auto exact = std::make_unique<ShiftInvertEngine>(std::move(M), config_, psd_, spectrum);
    if (exact->decide() == FourierMethod::ShiftInvert) return exact;
    const FourierInfoData report = exact->info();  // why the exact engine was refused: fill, windows, time model
    return bandOn(exact->releaseMatrix(), report);
}

std::unique_ptr<SpectralEngine> EngineSelector::bandOn(SpRow M, const FourierInfoData& report) const {
    const auto matrix = std::make_shared<const SpRow>(std::move(M));
    const double nnz = static_cast<double>(matrix->nonZeros());
    auto matvec = [matrix](const gsp::densevector_t<double>& v, gsp::densevector_t<double>& y) { y.noalias() = (*matrix) * v; };
    return std::make_unique<BandEngine>(matrix->rows(), matvec, report.lo, report.hi, nnz, config_, report);
}

}  // namespace gsp::detail
